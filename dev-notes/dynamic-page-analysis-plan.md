# Dynamic Page Analysis & Adaptive Question Generation

## The Problem

Right now, every page gets the same treatment: one summary + one set of questions. But PDFs have cover pages, tables of contents, reference lists, pages with one diagram and no text, pages dense with theory, and pages with examples. Treating them equally wastes LLM calls and produces bad questions from thin content.

## The Approach: One VLM Call to Triage

Instead of blindly generating questions for every page, add a **triage step** — a single structured LLM call that looks at the page image and decides what to do with it. This is the pattern used in production document AI pipelines: classify first, process selectively.

The research supports this. Chen, Yang & Gasevic (2019) identified nine strategies for selecting content with educational value, including filtering sentences by novelty and information density. Steuer et al. (2021) used keyword filtering and classifiers to extract content worth generating questions from. The core insight: **not all content deserves questions**.

## Implementation

### Step 1: The PageAnalysis Model

```python
from pydantic import BaseModel, Field
from typing import Literal


class PageAnalysis(BaseModel):
    """VLM's assessment of a single page before question generation."""

    page_type: Literal[
        "content",       # Normal educational content — generate questions
        "mixed",         # Some content + diagrams/tables — generate fewer questions
        "diagram_only",  # Mostly a figure/chart — generate 1 visual question
        "sparse",        # Very little content — generate 1 question at most
        "skip",          # Cover, TOC, references, blank, copyright — skip entirely
    ] = Field(
        description="Classify this page. "
                    "'content': dense educational text with concepts to teach. "
                    "'mixed': combination of text and diagrams/tables. "
                    "'diagram_only': page is dominated by a figure, chart, or image. "
                    "'sparse': very little text, not enough for multiple questions. "
                    "'skip': no educational value (cover page, table of contents, "
                    "references, bibliography, blank page, copyright notice, "
                    "author bios, acknowledgments, appendix headers)."
    )

    skip_reason: str = Field(
        default="",
        description="If page_type is 'skip', explain why in a few words. "
                    "e.g. 'table of contents', 'references list', 'blank page'"
    )

    key_concepts: list[str] = Field(
        default_factory=list,
        description="The 2-5 most important concepts/ideas on this page that "
                    "are worth generating questions about. Empty if skip."
    )

    has_process_or_sequence: bool = Field(
        default=False,
        description="True if the page describes a process, timeline, steps, "
                    "or any ordered sequence — suitable for ordering questions."
    )

    has_categories_or_groups: bool = Field(
        default=False,
        description="True if the page presents distinct categories, types, "
                    "or groupings — suitable for sorting questions."
    )

    has_comparisons: bool = Field(
        default=False,
        description="True if the page compares or contrasts two or more things "
                    "— suitable for matching questions."
    )

    has_definitions: bool = Field(
        default=False,
        description="True if the page introduces new terms with definitions "
                    "— suitable for fill-in-the-blank and true/false."
    )

    suggested_question_types: list[str] = Field(
        description="Which question types fit this page's content. Choose from: "
                    "true_false, matching, multiple_choice, fill_blank, "
                    "ordering, sorting, free_recall. "
                    "Consider: definitions → true_false + fill_blank, "
                    "comparisons → matching, processes → ordering, "
                    "categories → sorting, deep concepts → free_recall, "
                    "general understanding → multiple_choice."
    )

    suggested_question_count: int = Field(
        description="How many total questions to generate for this page. "
                    "Guidelines: skip=0, sparse=1, diagram_only=1-2, "
                    "mixed=2-3, content=3-5. Scale with concept density."
    )
```

### Step 2: The Triage Prompt

```python
self.triage_prompt = dedent("""\
    Analyze this page and determine:
    1. Is it worth generating questions from? (skip cover pages, TOC,
       references, blank pages, copyright, author bios)
    2. What types of content does it contain? (definitions, processes,
       comparisons, categories)
    3. Which question types best fit this content?
    4. How many questions should be generated? (scale with concept density)
    """)
```

### Step 3: The Triage Method

```python
def analyze_page(self, page_b64: str) -> PageAnalysis:
    response = Settings.llm.as_structured_llm(PageAnalysis).chat(
        messages=[
            ChatMessage(
                role="user",
                blocks=[
                    TextBlock(text=self.triage_prompt),
                    ImageBlock(url=page_b64),
                ]
            )
        ]
    )
    return response.raw
```

### Step 4: Updated Course Creation

```python
def create_course_for_pdf(self, pdf_path: Path) -> Path:
    course = Course(id=str(uuid7()), lessons=[])
    doc = fitz.open(pdf_path)

    for page_num, page in enumerate(doc, start=1):
        page_b64 = self.render_page_to_b64(page)

        # Step 1: Triage
        analysis = self.analyze_page(page_b64)

        if analysis.page_type == "skip":
            print(f"  ⏭ Page {page_num}: skipped ({analysis.skip_reason})")
            continue

        # Step 2: Summary (internal only — feeds question generation)
        summary = self.create_summary(page_b64)

        # Step 3: Generate questions based on triage recommendations
        questions = self.create_questions_adaptive(
            page_b64=page_b64,
            summary=summary,
            analysis=analysis,
        )

        if not questions:
            print(f"  ⏭ Page {page_num}: no questions generated")
            continue

        course.lessons.append(Lesson(
            id=str(uuid7()),
            image_uri=page_b64,
            summary=summary,
            questions=questions,
            got_correct=[],
            got_incorrect=[],
            page_num=page_num,
        ))

        print(f"  ✔ Page {page_num}: {len(questions)} questions "
              f"({', '.join(analysis.suggested_question_types)})")

    save_path = self.courses_dir / f"{course.id}.json"
    save_course(course=course, path=save_path)
    return save_path
```

### Step 5: Adaptive Question Generation

```python
# Maps question type names to (prompt, model_class, count_weight)
QUESTION_TYPE_CONFIG = {
    "true_false":       ("true_false_prompt",       TrueFalseQuestion),
    "matching":         ("matching_pairs_prompt",   MatchingQuestion),
    "multiple_choice":  ("multiple_choice_prompt",  MultipleChoiceQuestion),
    "fill_blank":       ("fill_in_blank_prompt",    FillInBlankQuestion),
    "ordering":         ("ordering_prompt",         OrderingQuestion),
    "sorting":          ("sorting_prompt",          SortingQuestion),
    "free_recall":      ("free_recall_prompt",      FreeRecallQuestion),
}


def create_questions_adaptive(self, page_b64, summary, analysis):
    """Generate only the question types the triage recommends."""
    all_questions = []
    budget = analysis.suggested_question_count

    for qtype in analysis.suggested_question_types:
        if budget <= 0:
            break

        config = QUESTION_TYPE_CONFIG.get(qtype)
        if not config:
            continue

        prompt_attr, model_class = config
        prompt = getattr(self, prompt_attr)

        # Ask for 1-2 of each type, staying within budget
        count = min(2, budget)
        full_prompt = (
            f"Page summary (for your reference, NOT shown to learner):\n"
            f"{summary}\n\n"
            f"Key concepts to cover: {', '.join(analysis.key_concepts)}\n\n"
            f"Generate {count}. {prompt}"
        )

        questions = self.generate_structured(page_b64, full_prompt, model_class)
        all_questions.extend(questions)
        budget -= len(questions)

    return all_questions
```

## How It Decides

```
Page image
    │
    ▼
┌──────────┐
│ TRIAGE   │ ← Single VLM call with PageAnalysis structured output
└──────────┘
    │
    ├─ skip?          → don't process (cover, TOC, refs, blanks)
    │
    ├─ sparse?        → 1 true/false or 1 multiple choice
    │
    ├─ diagram_only?  → 1-2 questions about what the diagram shows
    │
    ├─ mixed?         → 2-3 questions, types matched to content
    │
    └─ content?       → 3-5 questions, full type selection:
                            definitions found?    → true_false + fill_blank
                            comparisons found?    → matching
                            process/steps found?  → ordering
                            categories found?     → sorting
                            deep concepts found?  → free_recall + multiple_choice
```

## Why This Works

**One extra LLM call saves many.** The triage call is cheap (small structured output). It prevents wasting 3-5 expensive question generation calls on a references page.

**Question types match content structure.** Instead of generating the same mix for every page, the questions reflect what's actually on the page. A page full of definitions gets true/false and fill-in-the-blank. A page describing a process gets ordering questions. This produces higher-quality questions because each type is used where it naturally fits.

**The budget system prevents over-generation.** `suggested_question_count` scales with content density. A sparse page gets 1 question. A dense page gets 5. No page gets 10.

**`key_concepts` focuses the generation.** Passing the extracted concepts into the question generation prompt tells the LLM exactly what to teach through the questions — instead of letting it pick randomly from the page.

## Additional Pieces

### Mixed Question Types in Lesson Model

Your `Lesson` currently holds `list[MultipleChoiceQuestion]`. It needs to hold any type:

```python
from typing import Union

AnyQuestion = Union[
    TrueFalseQuestion,
    MatchingQuestion,
    MultipleChoiceQuestion,
    FillInBlankQuestion,
    OrderingQuestion,
    SortingQuestion,
    FreeRecallQuestion,
]

class Lesson(BaseModel):
    id: str
    image_uri: str
    summary: str
    questions: list[AnyQuestion]
    got_correct: list
    got_incorrect: list
    page_num: int
    status: LessonStatus = LessonStatus.LOCKED
```

For JSON serialization to work with the union type, add a `type` discriminator field to each question model:

```python
class TrueFalseQuestion(BaseModel, frozen=True):
    type: Literal["true_false"] = "true_false"
    # ... rest of fields

class MultipleChoiceQuestion(BaseModel, frozen=True):
    type: Literal["multiple_choice"] = "multiple_choice"
    # ... rest of fields

# Same pattern for all types
```

Then use a discriminated union:

```python
from typing import Annotated
from pydantic import Discriminator

AnyQuestion = Annotated[
    Union[
        TrueFalseQuestion,
        MatchingQuestion,
        MultipleChoiceQuestion,
        FillInBlankQuestion,
        OrderingQuestion,
        SortingQuestion,
        FreeRecallQuestion,
    ],
    Discriminator("type"),
]
```

### The `generate_structured` Method

```python
def generate_structured(self, page_b64: str, prompt: str, model_class) -> list:
    """Generate questions as structured output using a Pydantic model."""

    # Wrap in a list container so the LLM returns multiple questions
    class QuestionList(BaseModel):
        questions: list[model_class]

    try:
        response = Settings.llm.as_structured_llm(QuestionList).chat(
            messages=[
                ChatMessage(
                    role="user",
                    blocks=[
                        TextBlock(text=prompt),
                        ImageBlock(url=page_b64),
                    ]
                )
            ]
        )
        return response.raw.questions
    except Exception as e:
        print(f"  ⚠ Generation failed for {model_class.__name__}: {e}")
        return []
```

### Merging Sparse Pages into One Lesson

If three consecutive pages each have 1 question, that's three bad lessons. Merge them:

```python
def merge_sparse_lessons(self, pending: list[dict]) -> Lesson:
    """Combine multiple sparse page results into one lesson."""
    all_questions = []
    all_summaries = []
    page_nums = []

    for item in pending:
        all_questions.extend(item["questions"])
        all_summaries.append(item["summary"])
        page_nums.append(item["page_num"])

    return Lesson(
        id=str(uuid7()),
        image_uri=pending[0]["page_b64"],  # Use first page's image
        summary=" | ".join(all_summaries),
        questions=all_questions,
        got_correct=[],
        got_incorrect=[],
        page_num=page_nums[0],
    )
```

Updated course creation with merging:

```python
def create_course_for_pdf(self, pdf_path: Path) -> Path:
    course = Course(id=str(uuid7()), lessons=[])
    doc = fitz.open(pdf_path)
    sparse_buffer = []  # Accumulates sparse pages

    for page_num, page in enumerate(doc, start=1):
        page_b64 = self.render_page_to_b64(page)
        analysis = self.analyze_page(page_b64)

        if analysis.page_type == "skip":
            print(f"  ⏭ Page {page_num}: skipped ({analysis.skip_reason})")
            continue

        summary = self.create_summary(page_b64)
        questions = self.create_questions_adaptive(
            page_b64=page_b64,
            summary=summary,
            analysis=analysis,
        )

        if not questions:
            continue

        # If sparse, buffer it instead of creating a tiny lesson
        if analysis.page_type == "sparse":
            sparse_buffer.append({
                "page_b64": page_b64,
                "summary": summary,
                "questions": questions,
                "page_num": page_num,
            })
            # Flush when buffer has enough questions for a real lesson
            if sum(len(p["questions"]) for p in sparse_buffer) >= 3:
                course.lessons.append(self.merge_sparse_lessons(sparse_buffer))
                sparse_buffer = []
            continue

        # Normal page — flush any buffered sparse pages first
        if sparse_buffer:
            course.lessons.append(self.merge_sparse_lessons(sparse_buffer))
            sparse_buffer = []

        course.lessons.append(Lesson(
            id=str(uuid7()),
            image_uri=page_b64,
            summary=summary,
            questions=questions,
            got_correct=[],
            got_incorrect=[],
            page_num=page_num,
        ))

        print(f"  ✔ Page {page_num}: {len(questions)} questions")

    # Flush remaining sparse pages
    if sparse_buffer:
        course.lessons.append(self.merge_sparse_lessons(sparse_buffer))

    save_path = self.courses_dir / f"{course.id}.json"
    save_course(course=course, path=save_path)
    return save_path
```

### Cross-Page Concept Detection

Some concepts span multiple pages. Add a field to `PageAnalysis`:

```python
continues_from_previous: bool = Field(
    default=False,
    description="True if this page continues a topic from the previous page "
                "(e.g. a paragraph that started on the prior page, or a "
                "section that spans pages). If true, the question generator "
                "should consider both pages as one unit."
)
```

Then in course creation, when a page has `continues_from_previous=True`, pass the previous page's summary alongside it:

```python
if analysis.continues_from_previous and prev_summary:
    combined_summary = f"{prev_summary}\n\n{summary}"
else:
    combined_summary = summary

questions = self.create_questions_adaptive(
    page_b64=page_b64,
    summary=combined_summary,
    analysis=analysis,
)

prev_summary = summary  # Track for next iteration
```

### Fallback: Guaranteed Minimum

If the triage says "content" but question generation fails for every recommended type, fall back to multiple choice — the most general type:

```python
def create_questions_adaptive(self, page_b64, summary, analysis):
    all_questions = []
    budget = analysis.suggested_question_count

    for qtype in analysis.suggested_question_types:
        if budget <= 0:
            break

        config = QUESTION_TYPE_CONFIG.get(qtype)
        if not config:
            continue

        prompt_attr, model_class = config
        prompt = getattr(self, prompt_attr)

        count = min(2, budget)
        full_prompt = (
            f"Page summary (for your reference, NOT shown to learner):\n"
            f"{summary}\n\n"
            f"Key concepts to cover: {', '.join(analysis.key_concepts)}\n\n"
            f"Generate {count}. {prompt}"
        )

        questions = self.generate_structured(page_b64, full_prompt, model_class)
        all_questions.extend(questions)
        budget -= len(questions)

    # Fallback: if nothing was generated, try multiple choice
    if not all_questions and analysis.page_type != "skip":
        full_prompt = (
            f"Page summary (for your reference, NOT shown to learner):\n"
            f"{summary}\n\n"
            f"Generate 2. {self.multiple_choice_prompt}"
        )
        all_questions = self.generate_structured(
            page_b64, full_prompt, MultipleChoiceQuestion
        )

    return all_questions
```

### Cost Summary

For a 19-page PDF like the Duolingo whitepaper:

| Step | Calls per page | Pages processed | Total calls |
|---|---|---|---|
| **Without triage** | ~3 (summary + questions + agent) | 19 | ~57 |
| **With triage** | 1 (triage) + maybe 2-3 (summary + questions) | ~12 content pages | ~1 triage × 19 + ~3 × 12 = ~55 |

The savings grow with longer PDFs. A 200-page textbook might have 40% skippable pages (TOC, references, chapter headers, blank pages). That's 80 pages × 3 calls = **240 calls saved**.
