import base64
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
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
        description="The sentence with the literal placeholder '___' where the missing word goes. "
        "MUST contain '___'. Never put the answer word here. "
        "e.g. 'The process of ___ converts sunlight into energy.'"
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

    def __init__(self, courses_dir: Path, batch_size: int = 4):
        self.courses_dir = courses_dir
        self.batch_size = batch_size

        self._role = (
            "You are an expert educational content designer who creates "
            "quiz questions for a Duolingo-style learning app. You specialize "
            "in questions that teach through active recall and spaced repetition."
        )

        self.true_false_prompt = dedent(
            """\
            {role}

            ## Task
            Create exactly {{}} true/false statement(s) from the attached page image(s). \
            Return them using the provided structured output format.

            ## Requirements
            1. Write a **context** for each statement: a single self-contained teaching nugget \
            (one key fact the learner needs). Never reference "the text", "the page", or "the author".
            2. Write a clear **declarative statement** — not a question.
            3. Balance truth values: approximately half TRUE, half FALSE.
            4. FALSE statements must contain a **plausible misconception**, not an absurd claim.
            5. Write a 1-sentence **explanation** of why it is true or false.
            6. Write a **hint** that nudges toward the answer without revealing it.

            ## Example
            - Context: "Photosynthesis converts light energy into chemical energy stored in glucose."
            - Statement: "Photosynthesis produces oxygen as a byproduct." → TRUE
            - Statement: "Photosynthesis occurs primarily in the cell's mitochondria." → FALSE (common misconception — it occurs in chloroplasts)
            """
        ).format(role=self._role)

        self.matching_pairs_prompt = dedent(
            """\
            {role}

            ## Task
            Create exactly {{}} matching exercise(s) from the attached page image(s). \
            Return them using the provided structured output format.

            ## Requirements
            1. Write a **context**: a self-contained teaching nugget. No references to source material.
            2. Create **4-5 pairs** per exercise:
               - Left column: key terms, concepts, or names
               - Right column: definitions, descriptions, or roles
            3. Each pair must be **unambiguous** — only one correct match is possible.
            4. Pairs should test **conceptual understanding**, not surface-level vocabulary lookup.
            5. Distractibility: the right-column items should be similar enough that guessing is hard.
            """
        ).format(role=self._role)

        self.multiple_choice_prompt = dedent(
            """\
            {role}

            ## Task
            Create exactly {{}} multiple-choice question(s) from the attached page image(s). \
            Return them using the provided structured output format.

            ## Requirements
            1. Write a **context**: a self-contained teaching nugget. No references to source material.
            2. Write a clear, specific **question** about one concept.
            3. Provide exactly **2-3 distractors**, each targeting a specific misconception.
            4. Write a **hint** that nudges without revealing the answer.
            5. Vary **difficulty** across questions: 0.2 (recall a fact) → 0.5 (understand a relationship) → 0.8 (apply to a new scenario).
            6. Each question must cover a **different concept** — no overlapping topics.

            ## Distractor quality
            GOOD distractors represent beliefs a learner might actually hold:
            - Correct: "Review intervals grow longer over time"
            - Good distractor: "Review intervals stay the same length" (confuses fixed vs. expanding schedule)
            - Bad distractor: "Reviews should only happen on weekends" (nobody would think this)
            """
        ).format(role=self._role)

        self.sorting_prompt = dedent(
            """\
            {role}

            ## Task
            Create exactly {{}} sorting/categorization question(s) from the attached page image(s). \
            Return them using the provided structured output format.

            ## Requirements
            1. Write a **context**: a self-contained teaching nugget. No references to source material.
            2. Identify **2-3 distinct categories** from the material.
            3. Assign **2-3 items per category** (6-9 items total).
            4. Items should be **plausible in multiple categories** so the learner must reason, not guess by surface similarity.
            5. Write an **explanation** of why each item belongs in its category.
            6. Write a clear **instruction** telling the learner what to sort and by what criteria.
            """
        ).format(role=self._role)

        self.fill_in_blank_prompt = dedent(
            """\
            {role}

            ## Task
            Create exactly {{}} fill-in-the-blank question(s) from the attached page image(s). \
            Return them using the provided structured output format.

            ## Requirements
            1. Write a **context**: a self-contained teaching nugget. No references to source material.
            2. Write a sentence capturing a key fact, with exactly **one important word** replaced by the literal \
            three-underscore placeholder `___`. The `sentence_with_blank` field **MUST** contain `___` — never write the answer word in it.
            3. The blank should target a **core concept**, not a trivial word (articles, prepositions).
            4. Provide **1-2 alternative acceptable answers** (synonyms, common abbreviations).
            5. Write a **hint** that nudges without revealing the answer.
            6. Each question must cover a **different concept**.

            ## Example
            - Context: "The mitochondria is responsible for producing ATP through cellular respiration."
            - sentence_with_blank: "The ___ is often called the powerhouse of the cell."   ← note the `___`
            - correct_answer: "mitochondria" | accept_alternatives: ["mitochondrion"]

            ## Common mistake — do NOT do this
            - sentence_with_blank: "The mitochondria is often called the powerhouse of the cell."  ← WRONG, missing `___`
            """
        ).format(role=self._role)

        self.ordering_prompt = dedent(
            """\
            {role}

            ## Task
            Create exactly {{}} ordering/sequencing question(s) from the attached page image(s). \
            Return them using the provided structured output format.

            ## Requirements
            1. Write a **context**: a self-contained teaching nugget. No references to source material.
            2. Identify a **process, timeline, hierarchy, or logical sequence** in the material.
            3. List **3-5 items** in their correct order.
            4. Write a clear **instruction** specifying what to order by (chronologically, by step, by importance, etc.).
            5. Write an **explanation** of why this order matters.
            6. The ordering should be **unambiguous** — there must be one clearly correct sequence.
            """
        ).format(role=self._role)

        self.free_recall_prompt = dedent(
            """\
            {role}

            ## Task
            Create exactly {{}} free recall question(s) from the attached page image(s). \
            Return them using the provided structured output format.

            ## Requirements
            1. Write a **context**: a self-contained teaching nugget. No references to source material.
            2. Ask a question requiring **understanding and synthesis**, not rote memorization.
            3. Prefer "explain why...", "how does X relate to Y...", or "what would happen if..." over "name the..." or "list the...".
            4. Provide an **ideal answer** (1-2 sentences).
            5. List **2-4 key concepts** that a correct answer must reference.

            ## Example
            - Question: "Why does spaced repetition improve long-term retention compared to massed practice?"
            - Ideal answer: "Spaced repetition forces retrieval at increasing intervals, strengthening memory traces each time. Massed practice feels effective but produces shallow encoding that fades quickly."
            - Key concepts: ["retrieval", "intervals", "memory traces"]
            """
        ).format(role=self._role)

        self.triage_prompt = dedent(
            """\
            You are an expert educational content analyst. Analyze the attached page image \
            and classify it for quiz generation. Return your classification using the provided \
            structured output format.

            ## Step 1 — Page type
            Classify the page as exactly one of:
            - **content**: Dense educational text with teachable concepts
            - **mixed**: Combination of text and diagrams/tables
            - **diagram_only**: Dominated by a figure, chart, or image with minimal text
            - **sparse**: Some educational text but not enough for multiple questions
            - **skip**: No educational value — cover pages, table of contents, references, \
            bibliography, blank pages, copyright notices, author bios, acknowledgments, appendix headers

            If you classify as "skip", briefly state why (e.g., "table of contents").

            ## Step 2 — Question type recommendations
            Based on the content, recommend which question types to generate:
            - Definitions or key facts → true_false, fill_blank
            - Comparisons or paired concepts → matching
            - Processes or sequences → ordering
            - Categories or groupings → sorting
            - Deep concepts or relationships → free_recall, multiple_choice

            ## Step 3 — Question counts
            Scale the number of questions to page density:
            - sparse → 1 question total
            - diagram_only → 1-2 questions
            - mixed → 2-3 questions
            - content → 3-5 questions

            ## Step 4 — Continuation
            Does this page continue a topic from the previous page? \
            (e.g., a paragraph or section that spans across pages)
            """
        )

        self.summary_prompt = dedent(
            """\
            You are an expert educational content summarizer. Summarize the attached page \
            image(s) in exactly 2-3 sentences for a learner who has not seen the source material.

            Focus on:
            1. The **key concepts** and how they relate to each other
            2. Any **definitions, processes, or frameworks** introduced
            3. The **main takeaway** a learner should remember

            Write in plain language. Do not reference "the page", "the text", or "the author".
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
        max_retries: int = 2,
    ) -> T | None:
        user_blocks: list[TextBlock | ImageBlock] = [
            TextBlock(text="Analyze the attached page image(s)."),
            ImageBlock(url=self.page_bytes_to_b64(page1)),
        ]
        if page2:
            user_blocks.append(ImageBlock(url=self.page_bytes_to_b64(page2)))
        messages = [
            ChatMessage(role="system", blocks=[TextBlock(text=prompt)]),
            ChatMessage(role="user", blocks=user_blocks),
        ]

        structured_llm = Settings.llm.as_structured_llm(output_cls)
        last_err = None
        for attempt in range(max_retries + 1):
            try:
                response = structured_llm.chat(messages=messages)
                return response.raw
            except ValueError as e:
                last_err = e
                if attempt < max_retries:
                    print(f"  Retry {attempt + 1}/{max_retries} ({e})")
        raise last_err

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

    def _group_pages(
        self, full_analysis: list[tuple[int, bytes, PageAnalysis]]
    ) -> list[GroupInfo]:
        """Group analyzed pages, merging continuations into a single unit."""
        grouped: list[GroupInfo] = []
        i = 0
        while i < len(full_analysis):
            page_num, page, analysis = full_analysis[i]

            if analysis.page_type == "skip":
                i += 1
                continue

            if (
                i + 1 < len(full_analysis)
                and full_analysis[i + 1][2].continues_from_previous
                and full_analysis[i + 1][2].page_type != "skip"
            ):
                next_page_num, next_page, next_analysis = full_analysis[i + 1]
                grouped.append(
                    GroupInfo(
                        page_nums=[page_num, next_page_num],
                        pages=[page, next_page],
                        page_analysis=[analysis, next_analysis],
                    )
                )
                i += 2
            else:
                grouped.append(
                    GroupInfo(
                        page_nums=[page_num],
                        pages=[page],
                        page_analysis=[analysis],
                    )
                )
                i += 1
        return grouped

    def create_course_for_pdf(self, pdf_path: Path) -> Path:
        course = Course(id=str(uuid7()), lessons=[])
        self.my_course_dir = self.courses_dir / course.id
        self.my_course_dir.mkdir(exist_ok=True)

        doc = fitz.open(pdf_path)

        # Render all pages upfront so pixel data is ready for the pool
        pages = [
            (page_num, page.get_pixmap().tobytes())
            for page_num, page in enumerate(doc, start=1)
        ]

        # ── Phase 1: Batch triage ────────────────────────────────────────
        full_analysis: list[tuple[int, bytes, PageAnalysis] | None] = [None] * len(pages)
        with ThreadPoolExecutor(max_workers=self.batch_size) as pool:
            futures = {
                pool.submit(
                    self.prompt_structure_llm,
                    self.triage_prompt, PageAnalysis, page_bytes,
                ): idx
                for idx, (_page_num, page_bytes) in enumerate(pages)
            }
            for future in tqdm(
                as_completed(futures), total=len(futures), desc="Triaging pages"
            ):
                idx = futures[future]
                page_num, page_bytes = pages[idx]
                full_analysis[idx] = (page_num, page_bytes, future.result())

        # ── Phase 2: Group consecutive / continuation pages ──────────────
        grouped_pages = self._group_pages(full_analysis)

        # ── Phase 3: Batch question generation + summaries ───────────────
        question_types_class = {
            "true_false": (TrueFalseQuestion, self.true_false_prompt),
            "matching": (MatchingQuestion, self.matching_pairs_prompt),
            "multiple_choice": (MultipleChoiceQuestion, self.multiple_choice_prompt),
            "fill_blank": (FillInBlankQuestion, self.fill_in_blank_prompt),
            "ordering": (OrderingQuestion, self.ordering_prompt),
            "sorting": (SortingQuestion, self.sorting_prompt),
            "free_recall": (FreeRecallQuestion, self.free_recall_prompt),
        }

        group_results: dict[int, dict] = defaultdict(
            lambda: {"questions": [], "summary": ""}
        )

        with ThreadPoolExecutor(max_workers=self.batch_size) as pool:
            futures: dict = {}

            for g_idx, gi in enumerate(grouped_pages):
                plan = self.merge_question_recommendations(gi.page_analysis)
                page2 = gi.pages[1] if len(gi.pages) > 1 else None

                # Submit one task per question type per group
                for qi in plan:
                    if qi.question_count and qi.question_type in question_types_class:
                        q_cls, q_prompt = question_types_class[qi.question_type]
                        future = pool.submit(
                            self.create_questions,
                            q_prompt.format(qi.question_count),
                            q_cls, gi.pages[0], page2,
                        )
                        futures[future] = ("question", g_idx)

                # Submit summary generation alongside questions
                future = pool.submit(
                    self.prompt_structure_llm,
                    self.summary_prompt, Summary, gi.pages[0], page2,
                )
                futures[future] = ("summary", g_idx)

            for future in tqdm(
                as_completed(futures), total=len(futures),
                desc="Generating questions",
            ):
                task_type, g_idx = futures[future]
                try:
                    result = future.result()
                    if task_type == "question":
                        group_results[g_idx]["questions"].extend(result)
                    else:
                        group_results[g_idx]["summary"] = result.summary
                except Exception as err:
                    print(err)

        # ── Phase 4: Assemble lessons in page order ──────────────────────
        img_dir = self.my_course_dir / "images"
        img_dir.mkdir(exist_ok=True)

        for g_idx, gi in enumerate(grouped_pages):
            questions = group_results[g_idx]["questions"]
            summary = group_results[g_idx]["summary"]

            img_paths = [
                (img_dir / f"page_{pn}.png", pb)
                for pn, pb in zip(gi.page_nums, gi.pages)
            ]
            for img_path, img_bytes in img_paths:
                img_path.write_bytes(img_bytes)

            questions = self.scaffold_questions(questions)
            question_chunks = self.chunk_questions(questions)

            for chunk in question_chunks:
                chunk = self.scaffold_questions(chunk)
                course.lessons.append(
                    Lesson(
                        id=str(uuid7()),
                        summary=summary,
                        questions=chunk,
                        pages=[str(t[0]) for t in img_paths],
                        page_nums=gi.page_nums,
                    )
                )

        save_path = self.my_course_dir / "course.json"
        save_course(course=course, path=save_path)
        return save_path
