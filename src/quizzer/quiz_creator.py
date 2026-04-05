import base64
from enum import Enum
from pathlib import Path
from textwrap import dedent
from typing import Literal, TypeVar, Union
from uuid import uuid7

import fitz
from llama_index.core import Settings
from llama_index.core.llms import ChatMessage, ImageBlock, TextBlock
from pydantic import BaseModel, Field, create_model
from tqdm import tqdm

TYPE_ORDER = {
    "TrueFalseQuestion": 1, "MultipleChoiceQuestion": 2,
    "MatchingQuestion": 3, "SortingQuestion": 4,
    "FillInBlankQuestion": 5, "OrderingQuestion": 6,
    "FreeRecallQuestion": 7,
}

class Summary(BaseModel):
    """Represents the summary for a given image independent of any prior context."""
    
    summary: str


class TrueFalseQuestion(BaseModel, frozen=True):
    """A statement that is either true or false."""

    context: str = Field(
        description="A single teaching nugget - one key fact the learner needs "
        "to evaluate the statement. Must be self-contained and make sense "
        "without any source document."
    )
    statement: str = Field(
        description="A declarative statement derived from the material."
    )
    correct_answer: bool = Field(description="Whether the statement is true or false")
    hint: str = Field(
        description="A hint that makes it easier to get to the correct answer."
    )
    explanation: str = Field(description="Why the statement is true or false")
    difficulty: float = Field(
        default=0.2,
        ge=0.0,
        le=1.0,
        description="A floating-point number indicating the difficulty of the question (0.0=easy, 1.0=hard).",
    )


class MatchingQuestion(BaseModel, frozen=True):
    """A set of pairs to match. Learner sees both columns shuffled."""

    context: str = Field(
        description="A single teaching nugget - one key fact the learner needs "
        "to answer the question. Must be self-contained and make sense "
        "without any source document."
    )
    instruction: str = Field(
        default="Match each item on the left with its pair on the right."
    )
    pairs: list[tuple[str, str]] = Field(
        description="List of (term, definition) pairs. Min 3, max 6.",
        min_length=3,
        max_length=6,
    )
    difficulty: float = Field(
        default=0.3,
        ge=0.0,
        le=1.0,
        description="A floating-point number indicating the difficulty of the question (0.0=easy, 1.0=hard).",
    )


class MultipleChoiceQuestion(BaseModel, frozen=True):
    """
    Represents a multiple choice question with context, in which the first two choices need to be populated.
    Choices C, D can be populated as well, but they are optional.
    """

    context: str = Field(
        description="A single teaching nugget - one key fact the learner needs "
        "to answer the question. Must be self-contained and make sense "
        "without any source document."
    )
    question: str = Field(
        description="A clear, specific question about one concept from the material."
    )
    hint: str = Field(
        description="A nudge toward the answer without giving it away. "
        "Must also be self-contained - no references to source material. "
        "E.g. 'Think about what happens when intervals grow over time.'"
    )
    correct_answer: str = Field(
        description="The correct answer text. Must make sense on its own without reading any document."
    )
    distractors: list[str] = Field(
        min_length=2,
        max_length=3,
        description="2-3 wrong answers. Each MUST represent a specific, plausible "
        "misconception - not an irrelevant or unrelated statement. "
        "Example - if the correct answer is 'review intervals grow longer "
        "over time': "
        "GOOD distractor: 'review intervals stay the same length' "
        "(common misunderstanding of how spacing works) "
        "GOOD distractor: 'review intervals get shorter over time' "
        "(confuses spaced repetition with cramming). "
        "BAD distractor: 'reviews should only happen on weekends' "
        "(nobody would actually think this - it tests nothing).",
    )
    difficulty: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="0.0=easy (recall a definition), 0.5=medium (understand a relationship), 1.0=hard (apply to a new scenario)",
    )


class SortingQuestion(BaseModel, frozen=True):
    """Items to sort into categories."""

    context: str = Field(
        description="A single teaching nugget - one key fact the learner needs "
        "to answer the question. Must be self-contained and make sense "
        "without any source document."
    )
    instruction: str = Field(
        description="What to sort and by what criteria. e.g. 'Sort these techniques by whether they help short-term or long-term memory.'"
    )
    categories: dict[str, list[str]] = Field(
        description="Mapping of category name -> list of items that belong to it. "
        "2-3 categories, 2-3 items each. Items should be plausible in "
        "multiple categories so the learner must think, not just guess "
        "by surface similarity. "
    )
    explanation: str = Field(description="Why each item belongs in its category")
    difficulty: float = Field(default=0.5, ge=0.0, le=1.0, description="0.0=easy, 1.0=hard")


class FillInBlankQuestion(BaseModel, frozen=True):
    """A sentence with a blank. The learner types the missing word."""

    context: str = Field(
        description="A single teaching nugget - one key fact the learner needs "
        "to answer the question. Must be self-contained and make sense "
        "without any source document."
    )
    sentence_with_blank: str = Field(
        description="The sentence with '___' marking the blank. e.g. 'The process of ___ converts the sunlight into energy.'"
    )
    correct_answer: str = Field(
        description="The word or short phrase that fills the blank"
    )
    accept_alternatives: list[str] = Field(
        default_factory=list,
        description="Alternative acceptable answers (synonyms, spelling variants)",
    )
    hint: str = Field(default="", description="Optional hint shown if requested")
    difficulty: float = Field(
        default=0.6,
        ge=0.0,
        le=1.0,
        description="A floating-point number indicating the difficulty of the question (0.0=easy, 1.0=hard).",
    )


class OrderingQuestion(BaseModel, frozen=True):
    """Items that must be placed in a specific order."""

    context: str = Field(
        description="A single teaching nugget - one key fact the learner needs "
        "to answer the question. Must be self-contained and make sense "
        "without any source document."
    )
    instruction: str = Field(
        description="What the learner should order by. e.g. 'Put these steps in chronological order.'"
    )
    items_in_correct_order: list[str] = Field(
        description="The items in their correct sequence (3-6 items)",
        min_length=3,
        max_length=6,
    )
    explanation: str = Field(
        description="Brief explanation of why this is the correct order"
    )
    difficulty: float = Field(
        default=0.65,
        ge=0.0,
        le=1.0,
        description="A floating-point number indicating the difficulty of the question (0.0=easy, 1.0=hard).",
    )


class FreeRecallQuestion(BaseModel, frozen=True):
    """Open question requiring a short typed answer."""

    context: str = Field(
        description="A single teaching nugget - one key fact the learner needs "
        "to answer the question. Must be self-contained and make sense "
        "without any source document."
    )
    question: str = Field(description="The question to ask")
    ideal_answer: str = Field(description="The ideal short answer (1-2 sentences)")
    key_concepts: list[str] = Field(
        description="List of key terms/concepts that MUST appear in a correct answer"
    )
    difficulty: float = Field(
        default=0.85,
        ge=0.0,
        le=1.0,
        description="A floating-point number indicating the difficulty of the question (0.0=easy, 1.0=hard).",
    )


Question = Union[
    TrueFalseQuestion,
    MatchingQuestion,
    MultipleChoiceQuestion,
    SortingQuestion,
    FillInBlankQuestion,
    OrderingQuestion,
    FreeRecallQuestion,
]


class QuestionInfo(BaseModel):
    question_type: Literal[
        "true_false",
        "matching",
        "multiple_choice",
        "fill_blank",
        "ordering",
        "sorting",
        "free_recall",
    ]
    question_count: int = Field(
        description="How many total questions to generate for this question type."
    )


class PageAnalysis(BaseModel):
    """VLM's assessment of a single page before question generation."""

    page_type: Literal["content", "mixed", "diagram_only", "sparse", "skip"] = Field(
        description="Classify this page. "
        "'content': dense educational text with concepts to teach. "
        "'mixed': combination of text and diagrams/tables. "
        "'diagram_only': page is dominated by a figure, chart, or image. "
        "'sparse': very little text, not enough for multiple questions. "
        "'skip': no educational value (cover page, table of contents, "
        "references, bibliography, blank page, copyright notice, "
        "author bios, acknowledgements, appendix headers)."
    )

    skip_reason: str = Field(
        default="",
        description="If page_type is 'skip', explain why in a few words. "
        "e.g. 'table of contents', 'references list', 'blank page'",
    )

    suggested_question_types_and_count: list[QuestionInfo] = Field(
        description="Which question types fit this page's content. Choose from: "
        "true_false, matching, multiple_choice, fill_blank, "
        "ordering, sorting, free_recall. "
        "Consider: definitions -> true_false + fill_blank, "
        "comparisons -> matching, processes -> ordering, "
        "categories -> sorting, deep concepts -> free_recall, "
        "general understanding -> multiple_choice."
    )
    continues_from_previous: bool = Field(
        default=False,
        description="True if this page continues a topic from the previous page "
        "(e.g. a paragraph that started on the prior page, or a "
        "section that spans pages). If true, the question generator "
        "should consider both pages as one unit.",
    )


class LessonStatus(str, Enum):
    LOCKED = "locked"
    AVAILABLE = "available"
    COMPLETED = "completed"


class Lesson(BaseModel):
    id: str
    summary: str
    questions: list[Question]
    pages: list[str]  # filesystem paths to page images
    page_nums: list[int]


class Course(BaseModel):
    id: str
    lessons: list[Lesson]


def load_course(path: Path) -> Course:
    contents = path.read_text(encoding="utf-8")
    return Course.model_validate_json(contents)


def save_course(course: Course, path: Path):
    path.write_text(course.model_dump_json(), encoding="utf-8")


class GroupInfo(BaseModel):
    page_nums: list[int]
    pages: list[bytes]
    page_analysis: list[PageAnalysis]



T = TypeVar("T", bound=BaseModel)
V = TypeVar("V", bound=BaseModel)

class QuizCreator:

    def __init__(self, courses_dir: Path):
        self.courses_dir = courses_dir

        self.true_false_prompt = dedent(
            """\
            Generate {} true/false statement(s) from the page(s). For each:
            - Context is a teaching nugget - one key fact the learner needs to evaluate the statement
            - It must be self-contained - no "according to the text" or references to the source
            - Write a clear declarative statement (not a question)
            - Half should be TRUE, half FALSE
            - FALSE statements should contain a common misconception, not an absurd claim
            - Include a 1-sentence explanation of why it's true or false
            - Provide a short hint that nudges without giving it away
            """
        )
        self.matching_pairs_prompt = dedent(
            """\
            Generate {} matching exercise(s) from the page(s). Create 4-5 pairs where:
            - Context is a teaching nugget - one key fact the learner needs to understand the pairs
            - It must be self-contained - no "according to the text" or references to the source
            - Left column: key terms, concepts, or names from the material.
            - Right column: their definitions, descriptions, or roles.
            - Each pair must be unambiguous (only one correct match)
            - Pairs should test understanding, not just vocabulary lookup
            """
        )
        self.multiple_choice_prompt = dedent(
            """\
            Generate {} multiple-choice question(s) from the page(s). For each:
            - Context is a teaching nugget - one key fact the learner needs to answer the question
            - Question must be self-contained - no "according to the text" or references to the source
            - Provide exactly 2 distractors targeting specific misconceptions
            - Include a hint that nudges without giving it away
            - Vary difficulty from 0.2 (recall) to 0.8 (apply to a new scenario)
            - Each question should teach a DIFFERENT concept - no overlapping contexts
            """
        )
        self.sorting_prompt = dedent(
            """\
            Generate {} sorting/categorization question(s) from the page(s). Requirements:
            - Context is a teaching nugget - one key fact the learner needs to sort the items
            - Identify 2-3 distinct categories or groupings from the material
            - Assign 2-3 items to each category (6-9 items total)
            - Items should be plausible in multiple categories so sorting requires understanding
            - Include an explanation of why each item belongs where it does
            """
        )
        self.fill_in_blank_prompt = dedent(
            """\
            Generate {} fill-in-the-blank question(s) from the page(s). For each:
            - Context is a teaching nugget - one key fact the learner needs to fill in the blank
            - Question must be self-contained - no "according to the text" or references to the source
            - Write a sentence that captures a key fact, with exactly ONE important word replaced by '___'
            - Provide 1-2 alternative acceptable answers (synonyms)
            - Provide a short hint that nudges without giving it away
            - Each question should teach a DIFFERENT concept - no overlapping contexts
            """
        )
        self.ordering_prompt = dedent(
            """\
            Generate {} ordering/sequencing question(s) from the page(s). For each:
            - Context is a teaching nugget - one key fact the learner needs to understand the sequence
            - Question must be self-contained - no "according to the text" or references to the source
            - Identify a process, timeline, hierarchy, or logical sequence in the material
            - List 3-5 items in the CORRECT order
            - Write a brief explanation of why this order matters
            - The instruction should clearly state what to order by (chronologically, by importance, by step, etc.)
            """
        )
        self.free_recall_prompt = dedent(
            """\
            Generate {} free recall question(s) from the page(s). For each:
            - Context is a teaching nugget - one key fact the learner needs to attempt an answer
            - Question must be self-contained - no "according to the text" or references to the source
            - Ask a question that requires understanding, not just memorization
            - Provide an ideal 1-2 sentence answer
            - List 2-4 key concepts/terms that a correct answer MUST reference
            - Prefer "explain why" or "how does X relate to Y" over "name the..."
            """
        )

        self.triage_prompt = dedent(
            """\
            Look at the page(s) and determine:
            1. What type of page is it? (educational content, diagram, sparse text, \
            or skip - cover pages, table of contents, references, bibliography, \
            blank pages, copyright notices, author bios, acknowledgments)
            2. What question types best fit the content? (definitions -> true_false \
            + fill_blank, comparisons -> matching, processes -> ordering, \
            categories -> sorting, deep concepts -> free_recall + multiple_choice)
            3. How many of each type? (sparse=1 total, diagram=1-2, mixed=2-3, content=3-5)
            4. Does this page continue a topic from the previous page?
            """
        )

        self.summary_prompt = dedent(
            """\
            Summarize the page(s) in 2-3 sentences. Focus on:
            - The key concepts and their relationships
            - Any definitions, processes, or frameworks introduced
            - What a learner should take away from this page
            """
        )
    
    def scaffold_questions(self, questions: list[Question]) -> list[Question]:
        """Receptive types first, productive last. Easy before hard within type."""
        def key(q):
            return (TYPE_ORDER.get(type(q).__name__, 99), q.difficulty)
        return sorted(questions, key=key)
    
    def chunk_questions(self, questions: list[Question], max_per: int = 8):
        """Split into bite-sized chunks, round-robin across types for variety."""
        if len(questions) <= max_per:
            return [questions]
        
        by_type: dict[str, list] = {}
        for q in questions:
            by_type.setdefault(type(q).__name__, []).append(q)

        chunks: list[list] = []
        current: list = []
        type_queues = {t: list(qs) for t, qs in by_type.items()}

        while any(type_queues.values()):
            for t in list(type_queues.keys()):
                if type_queues[t]:
                    current.append(type_queues[t].pop(0))
                    if len(current) >= max_per:
                        chunks.append(current)
                        current = []
                else:
                    del type_queues[t]
        
        if current:
            chunks.append(current)
        return chunks
    
    def page_bytes_to_b64(self, page_bytes: bytes) -> str:
        base_encoding = base64.b64encode(page_bytes).decode()
        return f"data:image/png;base64,{base_encoding}"

    def merge_question_recommendations(
        self, analyses: list[PageAnalysis]
    ) -> list[QuestionInfo]:
        merged_counts: dict[str, int] = {}
        order: list[str] = []

        for analysis in analyses:
            for question_info in analysis.suggested_question_types_and_count:
                question_type = question_info.question_type
                if question_type not in merged_counts:
                    merged_counts[question_type] = 0
                    order.append(question_type)
                merged_counts[question_type] += question_info.question_count

        return [
            QuestionInfo(question_type=question_type, question_count=merged_counts[question_type])
            for question_type in order
            if merged_counts[question_type] > 0
        ]

    def prompt_structure_llm(
        self,
        prompt: str,
        output_cls: type[T],
        page1: bytes,
        page2: bytes | None = None,
    ) -> T | None:
        messages = [
            ChatMessage(
                role="user", blocks=[TextBlock(text=prompt), ImageBlock(url=self.page_bytes_to_b64(page1))]
            )
        ]
        if page2:
            messages[0].blocks.append(ImageBlock(url=self.page_bytes_to_b64(page2)))

        response = Settings.llm.as_structured_llm(output_cls).chat(messages=messages)
        return response.raw

    def create_questions(
        self, prompt: str, question_type: type[V], page1: bytes, page2: bytes | None
    ) -> list[V]:
        QuestionList = create_model(
            "QuestionList",
            questions=(
                list[question_type],
                Field(description="List of generated questions"),
            ),
        )
        return self.prompt_structure_llm(
            prompt=prompt,
            output_cls=QuestionList,
            page1=page1,
            page2=page2,
        ).questions

    def create_course_for_pdf(self, pdf_path: Path) -> Path:
        course = Course(id=str(uuid7()), lessons=[])
        self.my_course_dir = self.courses_dir / course.id
        self.my_course_dir.mkdir(exist_ok=True)

        doc = fitz.open(pdf_path)

        full_analysis = []
        for page_num, page in tqdm(enumerate(doc, start=1)):
            page = page.get_pixmap().tobytes()
            analysis = self.prompt_structure_llm(
                prompt=self.triage_prompt, output_cls=PageAnalysis, page1=page
            )
            full_analysis.append((page_num, page, analysis))

        grouped_pages: list[GroupInfo] = []
        i = 0
        while i < len(full_analysis):
            page_num, page, analysis = full_analysis[i]

            if analysis.page_type == "skip":
                i += 1
                continue

            # Check if the next page continues from this one
            if (
                i + 1 < len(full_analysis)
                and full_analysis[i + 1][2].continues_from_previous
                and full_analysis[i + 1][2].page_type != "skip"
            ):
                next_page_num, next_page, next_analysis = full_analysis[i + 1]
                grouped_pages.append(
                    GroupInfo(
                        page_nums=[page_num, next_page_num],
                        pages=[page, next_page],
                        page_analysis=[analysis, next_analysis],
                    )
                )
                i += 2
            else:
                grouped_pages.append(
                    GroupInfo(
                        page_nums=[page_num],
                        pages=[page],
                        page_analysis=[analysis],
                    )
                )
                i += 1

        for group_info in tqdm(grouped_pages):
            question_types_class = {
                "true_false": (TrueFalseQuestion, self.true_false_prompt),
                "matching": (MatchingQuestion, self.matching_pairs_prompt),
                "multiple_choice": (
                    MultipleChoiceQuestion,
                    self.multiple_choice_prompt,
                ),
                "fill_blank": (FillInBlankQuestion, self.fill_in_blank_prompt),
                "ordering": (OrderingQuestion, self.ordering_prompt),
                "sorting": (SortingQuestion, self.sorting_prompt),
                "free_recall": (FreeRecallQuestion, self.free_recall_prompt),
            }

            questions = []
            question_plan = self.merge_question_recommendations(group_info.page_analysis)
            for questioninfo in question_plan:
                try:
                    question_cls, question_prompt = question_types_class[
                        questioninfo.question_type
                    ]
                    num_questions = questioninfo.question_count
                    if num_questions:
                        questions += self.create_questions(
                            prompt=question_prompt.format(num_questions),
                            question_type=question_cls,
                            page1=group_info.pages[0],
                            page2=(
                                group_info.pages[1]
                                if len(group_info.pages) > 1
                                else None
                            ),
                        )
                except Exception as err:
                    print(err)

            summary = self.prompt_structure_llm(
                prompt=self.summary_prompt,
                output_cls=Summary,
                page1=group_info.pages[0],
                page2=group_info.pages[1] if len(group_info.pages) > 1 else None,
            ).summary

            img_dir = self.my_course_dir / "images"
            img_dir.mkdir(exist_ok=True)

            img_paths = [(img_dir / f"page_{page_num}.png", page_bytes) for page_num, page_bytes in zip(group_info.page_nums, group_info.pages)]
            for img_path, img_bytes in img_paths:
                img_path.write_bytes(img_bytes)
            
            questions = self.scaffold_questions(questions)
            question_chunks = self.chunk_questions(questions)

            for chunk_idx, chunk in enumerate(question_chunks):
                chunk = self.scaffold_questions(chunk)

                course.lessons.append(
                    Lesson(
                        id=str(uuid7()),
                        summary=summary,
                        questions=chunk,
                        pages=[str(t[0]) for t in img_paths],
                        page_nums=group_info.page_nums,
                    )
                )

        save_path = self.my_course_dir / "course.json"
        save_course(course=course, path=save_path)
        return save_path
