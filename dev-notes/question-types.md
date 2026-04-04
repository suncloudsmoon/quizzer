# Question Types to Add to Your Quizzer App

Your app currently has only `MultipleChoiceQuestion`. Below are 6 additional question types inspired by how Duolingo and other learning platforms structure exercises, ordered from easiest (receptive) to hardest (productive) — which is exactly the scaffolding progression Duolingo uses within each concept.

Each section includes: what the type is, why it works (with research), who does it, and a minimal working implementation that plugs into your existing codebase.

---

## The Scaffolding Ladder

Duolingo doesn't pick question types randomly. It follows a progression from recognition → guided production → free recall. This is grounded in the scaffolding principle (Wood et al., 1976) and the Duolingo whitepaper's own description of starting with "receptive exercises with tappable hints."

Your app should present these types **in order per concept**:

```
1. True/False          ← recognition (easiest)
2. Matching Pairs       ← association
3. Multiple Choice      ← discrimination (you have this)
4. Fill in the Blank    ← cued recall
5. Ordering/Sequencing  ← structural understanding
6. Free Recall          ← production (hardest)
```

As a learner demonstrates mastery (via your spaced repetition data), they graduate from type 1 toward type 6 for that concept.

---

## 1. True/False

**What it is:** A statement the learner marks as true or false. The simplest possible question format.

**Why it works:** True/false questions test *recognition* — the lowest cognitive load. They're ideal as the first encounter with a concept because learners only need to evaluate, not produce. Research shows true/false with immediate corrective feedback is effective for identifying misconceptions (Roediger & Marsh, 2005). Duolingo uses this pattern in its language app when asking "Is this sentence correct?" after showing a translated sentence.

**Who does it:** Duolingo ("Is this correct?"), Kahoot (core format), Quizlet (true/false mode), Brilliant (statement evaluation in logic courses).

### Data Model

```python
class TrueFalseQuestion(BaseModel, frozen=True):
    """A statement that is either true or false."""
    statement: str = Field(description="A declarative statement derived from the material")
    correct_answer: bool = Field(description="Whether the statement is true or false")
    explanation: str = Field(description="Why the statement is true or false")
    difficulty: float = Field(default=0.2, description="0.0=easy, 1.0=hard")
```

### Quiz Logic

```python
def ask_true_false(q: TrueFalseQuestion) -> bool:
    print(f"\nTrue or False: {q.statement}")
    while True:
        answer = input("(t)rue / (f)alse: ").strip().lower()
        if answer in ("t", "true"):
            user_answer = True
            break
        elif answer in ("f", "false"):
            user_answer = False
            break
        print("  Please enter 't' or 'f'.")

    correct = user_answer == q.correct_answer
    if correct:
        print("✅ Correct!")
    else:
        label = "True" if q.correct_answer else "False"
        print(f"❌ The answer is {label}.")
    print(f"   {q.explanation}")
    return correct
```

### LLM Prompt Fragment

```
Generate 3 true/false statements from this page. For each:
- Write a clear declarative statement (not a question)
- Half should be TRUE, half FALSE
- FALSE statements should contain a common misconception, not an absurd claim
- Include a 1-sentence explanation of why it's true or false
```

---

## 2. Matching Pairs

**What it is:** Two columns of items. The learner matches each item in column A to its pair in column B.

**Why it works:** Matching tests *association* — whether learners can connect related concepts. It leverages the analogical reasoning the Duolingo whitepaper emphasizes (Ellis, 2005; Gentner & Smith, 2013). Duolingo's "Tap the pairs" exercise uses exactly this format: half the boxes are in one language, half in another, and you tap pairs. It's harder than true/false (you must discriminate among multiple options) but easier than free recall (all answers are visible).

**Who does it:** Duolingo ("Tap the pairs"), Quizlet (match mode — timed pair matching), Kahoot (match question type), Anki (cloze overlapper for related facts).

### Data Model

```python
class MatchingQuestion(BaseModel, frozen=True):
    """A set of pairs to match. Learner sees both columns shuffled."""
    instruction: str = Field(default="Match each item on the left with its pair on the right.")
    pairs: list[tuple[str, str]] = Field(
        description="List of (term, definition) pairs. Min 3, max 6.",
        min_length=3,
        max_length=6
    )
    difficulty: float = Field(default=0.3, description="0.0=easy, 1.0=hard")
```

### Quiz Logic

```python
import random

def ask_matching(q: MatchingQuestion) -> bool:
    terms = [p[0] for p in q.pairs]
    definitions = [p[1] for p in q.pairs]
    shuffled_defs = definitions.copy()
    random.shuffle(shuffled_defs)

    print(f"\n{q.instruction}")
    print("\nTerms:")
    for i, term in enumerate(terms, 1):
        print(f"  {i}. {term}")
    print("\nDefinitions:")
    for letter_idx, defn in enumerate(shuffled_defs):
        letter = chr(ord('a') + letter_idx)
        print(f"  {letter}) {defn}")

    print("\nType your matches (e.g. '1a 2c 3b'):")
    raw = input(">>> ").strip().lower().split()

    correct_count = 0
    for match_str in raw:
        if len(match_str) < 2:
            continue
        try:
            num = int(match_str[:-1]) - 1
            letter = ord(match_str[-1]) - ord('a')
            if 0 <= num < len(terms) and 0 <= letter < len(shuffled_defs):
                if shuffled_defs[letter] == definitions[num]:
                    correct_count += 1
        except (ValueError, IndexError):
            continue

    total = len(q.pairs)
    all_correct = correct_count == total
    if all_correct:
        print(f"✅ All {total} pairs correct!")
    else:
        print(f"❌ {correct_count}/{total} correct.")
        print("  Correct pairs:")
        for term, defn in q.pairs:
            print(f"    {term} → {defn}")
    return all_correct
```

### LLM Prompt Fragment

```
Generate a matching exercise from this page. Create 4-5 pairs where:
- Left column: key terms, concepts, or names from the material
- Right column: their definitions, descriptions, or roles
- Each pair must be unambiguous (only one correct match)
- Pairs should test understanding, not just vocabulary lookup
```

---

## 3. Fill in the Blank

**What it is:** A sentence or short passage with one or more key words removed. The learner types the missing word(s).

**Why it works:** Fill-in-the-blank tests *cued recall* — the learner must produce an answer, but with strong context cues from the surrounding sentence. This is significantly harder than recognition (multiple choice) because all answers are visible in MC, but here the learner must retrieve from memory. Research shows fill-in-the-blank produces stronger long-term retention than recognition-based formats (Kang et al., 2007). Duolingo uses "Complete the translation" (type the missing word in a translated sentence) as a core exercise type. The Duolingo wiki describes it as: "A sentence is presented and its translation is missing a word and you must type it."

**Who does it:** Duolingo ("Complete the translation", "Fill in the blank"), Khan Academy (fill-in exercises in math), Quizlet (write mode), every LMS (Canvas, Blackboard, etc.).

### Data Model

```python
class FillInBlankQuestion(BaseModel, frozen=True):
    """
    A sentence with a blank. The learner types the missing word.
    The sentence_with_blank uses '___' to mark where the answer goes.
    """
    sentence_with_blank: str = Field(
        description="The sentence with '___' marking the blank. e.g. 'The process of ___ converts sunlight into energy.'"
    )
    correct_answer: str = Field(description="The word or short phrase that fills the blank")
    accept_alternatives: list[str] = Field(
        default_factory=list,
        description="Alternative acceptable answers (synonyms, spelling variants)"
    )
    hint: str = Field(default="", description="Optional hint shown if requested")
    difficulty: float = Field(default=0.6, description="0.0=easy, 1.0=hard")
```

### Quiz Logic

```python
def ask_fill_in_blank(q: FillInBlankQuestion) -> bool:
    print(f"\nFill in the blank:")
    print(f"  {q.sentence_with_blank}")
    if q.hint:
        show_hint = input("  Need a hint? (y/n): ").strip().lower()
        if show_hint == "y":
            print(f"  💡 {q.hint}")

    answer = input("  Your answer: ").strip()

    # Check against correct answer and alternatives (case-insensitive)
    all_acceptable = [q.correct_answer] + q.accept_alternatives
    correct = any(
        answer.lower() == acceptable.lower()
        for acceptable in all_acceptable
    )

    if correct:
        print("✅ Correct!")
    else:
        print(f"❌ The answer is: {q.correct_answer}")
        completed = q.sentence_with_blank.replace("___", f"**{q.correct_answer}**")
        print(f"   {completed}")
    return correct
```

### LLM Prompt Fragment

```
Generate 3 fill-in-the-blank questions from this page. For each:
- Write a sentence that captures a key fact, with exactly ONE important word replaced by '___'
- The blank should test a concept, not a trivial word (not "the" or "a")
- Provide 1-2 alternative acceptable answers (synonyms)
- Provide a short hint that nudges without giving it away
```

---

## 4. Ordering / Sequencing

**What it is:** A list of items (steps, events, concepts) presented in scrambled order. The learner arranges them correctly.

**Why it works:** Ordering tests *structural understanding* — whether the learner grasps how concepts relate to each other in sequence. It's a form of the "arrange all the words" exercise Duolingo uses, where learners rearrange shuffled words to form a grammatically correct sentence. In a general knowledge context, it tests whether you understand the process, timeline, or hierarchy — not just isolated facts. Research on sequencing tasks shows they activate deeper processing than recognition tasks (Jonassen, 2000).

**Who does it:** Duolingo ("Arrange all the words" — reorder words into a correct sentence), Brilliant (reorder proof steps), Khan Academy (order the steps of a process), most LMS platforms (ordering question type).

### Data Model

```python
class OrderingQuestion(BaseModel, frozen=True):
    """Items that must be placed in a specific order."""
    instruction: str = Field(
        description="What the learner should order by. e.g. 'Put these steps in chronological order.'"
    )
    items_in_correct_order: list[str] = Field(
        description="The items in their correct sequence (3-6 items)",
        min_length=3,
        max_length=6
    )
    explanation: str = Field(description="Brief explanation of why this is the correct order")
    difficulty: float = Field(default=0.65, description="0.0=easy, 1.0=hard")
```

### Quiz Logic

```python
import random

def ask_ordering(q: OrderingQuestion) -> bool:
    items = q.items_in_correct_order.copy()
    shuffled = items.copy()
    # Ensure shuffled order differs from correct
    while shuffled == items:
        random.shuffle(shuffled)

    print(f"\n{q.instruction}")
    print("Put these in the correct order (type the numbers, e.g. '3 1 4 2'):\n")
    for i, item in enumerate(shuffled, 1):
        print(f"  {i}. {item}")

    raw = input("\nYour order: ").strip().split()
    try:
        user_order = [shuffled[int(n) - 1] for n in raw]
    except (ValueError, IndexError):
        print("  Invalid input.")
        user_order = []

    correct = user_order == items
    if correct:
        print("✅ Correct order!")
    else:
        print("❌ Not quite. The correct order is:")
        for i, item in enumerate(items, 1):
            print(f"   {i}. {item}")
    print(f"   {q.explanation}")
    return correct
```

### LLM Prompt Fragment

```
Generate 2 ordering/sequencing questions from this page. For each:
- Identify a process, timeline, hierarchy, or logical sequence in the material
- List 3-5 items in the CORRECT order
- Write a brief explanation of why this order matters
- The instruction should clearly state what to order by (chronologically, by importance, by step, etc.)
```

---

## 5. Free Recall (Short Answer)

**What it is:** An open-ended question where the learner types a short answer from memory. An LLM evaluates correctness.

**Why it works:** Free recall is the hardest question type because there are no cues, options, or word banks — the learner must produce the answer entirely from memory. Research consistently shows that retrieval practice (forcing yourself to recall rather than recognize) produces the strongest long-term memory (Roediger & Karpicke, 2006). This is the "testing effect." Duolingo's hardest exercises are free-form translations where you type a full sentence with no word bank. In your PDF-quiz context, this is equivalent to asking a conceptual question that requires a short typed answer.

**Who does it:** Duolingo (type full translation without word bank), Anki (type-answer cards), Brilliant (open-ended numerical answers), Khan Academy (free-response problems).

### Data Model

```python
class FreeRecallQuestion(BaseModel, frozen=True):
    """Open question requiring a short typed answer. Graded by fuzzy match or LLM."""
    question: str = Field(description="The question to ask")
    ideal_answer: str = Field(description="The ideal short answer (1-2 sentences)")
    key_concepts: list[str] = Field(
        description="List of key terms/concepts that MUST appear in a correct answer"
    )
    difficulty: float = Field(default=0.85, description="0.0=easy, 1.0=hard")
```

### Quiz Logic (with simple keyword grading)

```python
def ask_free_recall_simple(q: FreeRecallQuestion) -> bool:
    """Grade by checking if key concepts appear in the answer."""
    print(f"\n{q.question}")
    print("(Type your answer — no multiple choice here!)\n")
    answer = input(">>> ").strip().lower()

    if not answer:
        print("❌ No answer provided.")
        print(f"   The answer is: {q.ideal_answer}")
        return False

    # Check how many key concepts the answer contains
    found = [kc for kc in q.key_concepts if kc.lower() in answer]
    score = len(found) / len(q.key_concepts) if q.key_concepts else 0

    if score >= 0.7:
        print(f"✅ Good answer! You hit {len(found)}/{len(q.key_concepts)} key points.")
        return True
    elif score >= 0.4:
        print(f"🟡 Partial credit — {len(found)}/{len(q.key_concepts)} key points.")
        missing = [kc for kc in q.key_concepts if kc.lower() not in answer]
        print(f"   You missed: {', '.join(missing)}")
        print(f"   Full answer: {q.ideal_answer}")
        return False
    else:
        print(f"❌ Not quite.")
        print(f"   The answer is: {q.ideal_answer}")
        return False
```

### Quiz Logic (with LLM grading — more accurate)

```python
from llama_index.core import Settings
from llama_index.core.llms import ChatMessage

def ask_free_recall_llm(q: FreeRecallQuestion) -> bool:
    """Grade using the LLM for semantic correctness."""
    print(f"\n{q.question}")
    print("(Type your answer — no multiple choice here!)\n")
    answer = input(">>> ").strip()

    if not answer:
        print("❌ No answer provided.")
        print(f"   The answer is: {q.ideal_answer}")
        return False

    grading_prompt = f"""Grade this answer. Respond with ONLY "correct", "partial", or "incorrect".

Question: {q.question}
Ideal answer: {q.ideal_answer}
Key concepts that should be mentioned: {', '.join(q.key_concepts)}
Student's answer: {answer}

Grade:"""

    response = Settings.llm.chat([ChatMessage(role="user", content=grading_prompt)])
    grade = response.message.content.strip().lower()

    if "correct" in grade and "incorrect" not in grade:
        print("✅ Correct!")
        return True
    elif "partial" in grade:
        print(f"🟡 Partially correct.")
        print(f"   Ideal answer: {q.ideal_answer}")
        return False
    else:
        print(f"❌ Not quite.")
        print(f"   The answer is: {q.ideal_answer}")
        return False
```

### LLM Prompt Fragment

```
Generate 2 free recall questions from this page. For each:
- Ask a question that requires understanding, not just memorization
- Provide an ideal 1-2 sentence answer
- List 2-4 key concepts/terms that a correct answer MUST reference
- Prefer "explain why" or "what is the relationship between" questions over "name the..."
```

---

## 6. Concept Sorting (Bonus — Duolingo Math style)

**What it is:** Items that belong to 2-3 categories, shown in a mixed list. The learner sorts each item into the correct category.

**Why it works:** The Duolingo whitepaper describes how the Math app uses spatial alignment so "learners draw connections between similar elements and notice where they are different." Sorting forces the learner to evaluate each item against multiple categories simultaneously, engaging the analogical reasoning and pattern detection the paper emphasizes. Research on categorization tasks shows they promote deeper conceptual understanding than simple recognition (Chi et al., 1994).

**Who does it:** Duolingo Math (sorting shapes, numbers into categories), Brilliant (classify objects by properties), Quizlet (learn mode with category buckets).

### Data Model

```python
class SortingQuestion(BaseModel, frozen=True):
    """Items to sort into categories."""
    instruction: str = Field(
        description="e.g. 'Sort these into the correct category.'"
    )
    categories: dict[str, list[str]] = Field(
        description="Mapping of category name -> list of items that belong to it. 2-3 categories."
    )
    difficulty: float = Field(default=0.5, description="0.0=easy, 1.0=hard")
```

### Quiz Logic

```python
import random

def ask_sorting(q: SortingQuestion) -> bool:
    # Flatten and shuffle all items
    all_items = []
    for category, items in q.categories.items():
        for item in items:
            all_items.append((item, category))
    random.shuffle(all_items)

    cat_names = list(q.categories.keys())
    print(f"\n{q.instruction}")
    print(f"Categories: {', '.join(cat_names)}\n")

    correct_count = 0
    total = len(all_items)

    for item, true_category in all_items:
        print(f"  '{item}' belongs to:")
        for i, cat in enumerate(cat_names, 1):
            print(f"    {i}. {cat}")
        choice = input("  Your choice (number): ").strip()
        try:
            chosen_cat = cat_names[int(choice) - 1]
        except (ValueError, IndexError):
            chosen_cat = ""

        if chosen_cat == true_category:
            print("    ✅")
            correct_count += 1
        else:
            print(f"    ❌ It belongs to '{true_category}'")

    all_correct = correct_count == total
    print(f"\n{'✅' if all_correct else '❌'} {correct_count}/{total} sorted correctly.")
    return all_correct
```

### LLM Prompt Fragment

```
Generate 1 sorting/categorization question from this page. Requirements:
- Identify 2-3 distinct categories or groupings from the material
- Assign 2-3 items to each category (6-9 items total)
- Items should require understanding to categorize, not just surface features
- Example: if the page discusses multiple theories, sort their characteristics
```

---

## Unified Question Type for Your Lesson Model

Here's how to integrate all types into your existing `Lesson` model using a discriminated union:

```python
from typing import Union, Literal
from pydantic import BaseModel, Field

class TrueFalseQuestion(BaseModel, frozen=True):
    type: Literal["true_false"] = "true_false"
    statement: str
    correct_answer: bool
    explanation: str
    difficulty: float = 0.2

class MatchingQuestion(BaseModel, frozen=True):
    type: Literal["matching"] = "matching"
    instruction: str = "Match each item with its pair."
    pairs: list[tuple[str, str]]
    difficulty: float = 0.3

class MultipleChoiceQuestion(BaseModel, frozen=True):
    type: Literal["multiple_choice"] = "multiple_choice"
    question: str
    context: str
    hint: str
    correct_choice: Literal["a", "b", "c", "d"]
    correct_choice_explanation: str
    choice_a: str
    choice_b: str
    choice_c: str | None = None
    choice_d: str | None = None
    difficulty: float = 0.5

class FillInBlankQuestion(BaseModel, frozen=True):
    type: Literal["fill_in_blank"] = "fill_in_blank"
    sentence_with_blank: str
    correct_answer: str
    accept_alternatives: list[str] = []
    hint: str = ""
    difficulty: float = 0.6

class OrderingQuestion(BaseModel, frozen=True):
    type: Literal["ordering"] = "ordering"
    instruction: str
    items_in_correct_order: list[str]
    explanation: str
    difficulty: float = 0.65

class FreeRecallQuestion(BaseModel, frozen=True):
    type: Literal["free_recall"] = "free_recall"
    question: str
    ideal_answer: str
    key_concepts: list[str]
    difficulty: float = 0.85

class SortingQuestion(BaseModel, frozen=True):
    type: Literal["sorting"] = "sorting"
    instruction: str
    categories: dict[str, list[str]]
    difficulty: float = 0.5

# The union — use this as the question type in your Lesson
Question = Union[
    TrueFalseQuestion,
    MatchingQuestion,
    MultipleChoiceQuestion,
    FillInBlankQuestion,
    OrderingQuestion,
    FreeRecallQuestion,
    SortingQuestion,
]

class Lesson(BaseModel):
    id: str
    summary: str
    questions: list[Question]  # <-- Now holds any question type
    got_correct: list
    got_incorrect: list
    page_num: int
    status: LessonStatus = LessonStatus.LOCKED
```

### Dispatcher

```python
def ask_question(q: Question) -> bool:
    """Route to the right handler based on question type."""
    match q.type:
        case "true_false":
            return ask_true_false(q)
        case "matching":
            return ask_matching(q)
        case "multiple_choice":
            return ask_multiple_choice(q)  # your existing MC handler
        case "fill_in_blank":
            return ask_fill_in_blank(q)
        case "ordering":
            return ask_ordering(q)
        case "free_recall":
            return ask_free_recall_simple(q)  # or ask_free_recall_llm
        case "sorting":
            return ask_sorting(q)
```

---

## Summary

| Type | Cognitive Level | Difficulty | When to Use |
|---|---|---|---|
| True/False | Recognition | 0.2 | First encounter with a concept |
| Matching | Association | 0.3 | Connecting related ideas |
| Multiple Choice | Discrimination | 0.5 | Testing understanding with cues |
| Fill in Blank | Cued recall | 0.6 | Confirming key terminology |
| Ordering | Structural | 0.65 | Testing process/sequence understanding |
| Sorting | Categorization | 0.5 | Comparing/contrasting groups |
| Free Recall | Production | 0.85 | Deep mastery, no scaffolding |

**The Duolingo pattern:** As a learner's spaced repetition data shows mastery on a concept (high `repetitions`, high `easiness_factor`), graduate them from easier types to harder types for that same concept. This is the exercise-level scaffolding that Duolingo actually does — not progressive hints within a single question, but progressively harder *question formats* over time.
