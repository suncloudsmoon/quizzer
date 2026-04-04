# Step-by-Step: Integrating the Duolingo Method

**Your architecture:**
- `quiz_creator.py` — generates courses from PDFs (runs once per document, offline)
- `quiz_handler.py` — serves questions to users at runtime via `serve_course(course: Course)`

**The data rule:** The course JSON is **read-only** after generation. All learner-specific state lives in a **single learner state JSON file**. Multiple learners on the same course = multiple state files.

**Serialization rule:** All dataclasses use `dataclasses.asdict()` for saving and `dacite.from_dict()` for loading. No custom `to_dict`/`from_dict` methods anywhere.

---

## Table of Contents

1. [Install dacite](#step-0-install-dacite)
2. [New file: `learner_state.py`](#step-1-create-learner_statepy) — all runtime state models
3. [Modify `quiz_creator.py`](#step-2-modify-quiz_creatorpy) — question generation improvements
4. [Do NOT modify your data models](#step-3-do-not-modify-your-data-models) — course stays read-only
5. [Build the session engine](#step-4-build-the-session-engine-in-quiz_handlerpy) — the heart of `quiz_handler.py`
6. [Wire up `serve_course`](#step-5-rewrite-serve_course) — put it all together
7. [Verification checklist](#step-6-verification-checklist)

---

## Step 0: Install dacite

```bash
pip install dacite
```

`dacite` gives us `from_dict(data_class=MyClass, data=my_dict)` which recursively reconstructs nested dataclasses from plain dicts. Combined with `dataclasses.asdict()` (which recursively converts dataclasses to dicts), we get clean round-trip serialization with zero boilerplate.

The one wrinkle: `asdict()` preserves `set` objects, which aren't JSON-serializable. We handle this with a small recursive helper that converts sets to sorted lists before dumping. On load, dacite's `Config(cast=[set])` casts them back.

---

## Step 1: Create `learner_state.py`

This is a **new file**. Create it in the same directory as your other files.

> **Bugs in your current draft (fixed below):**
> 1. `SM2Stats.from_question_difficulty` — you wrote `next_review_iso=` but the field is called `next_review`. This will crash with `TypeError: unexpected keyword argument`.
> 2. `SM2Stats.is_due` — you wrote `self.next_view` instead of `self.next_review`. Typo → `AttributeError`.
> 3. `LearnerProgress.start_session` — the `self.last_session_date = today` and `self.longest_streak = max(...)` lines are indented inside the `else` block, so they never run on the first session. The learner's first session date never gets recorded and streak never updates.
> 4. `LearnerProgress.last_session_date` defaults to `None`. This is fine for logic, but `asdict()` will serialize it as `null`, and `dacite` will reconstruct it as `None` — which is consistent. Just be aware `date.fromisoformat(None)` would crash, but your `if not self.last_session_date` guard catches it.

Here is the complete, corrected file:

```python
# learner_state.py

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta, date
from enum import Enum
from pathlib import Path

from dacite import from_dict, Config

from quiz_creator import Question, Course


# ---------------------------------------------------------------------------
# JSON helper — asdict() preserves sets, which json.dumps can't handle.
# This recursively converts sets → sorted lists. dacite casts them back.
# ---------------------------------------------------------------------------

def _json_safe(obj):
    """Recursively convert an asdict() output to be JSON-serializable."""
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    elif isinstance(obj, set):
        return sorted(_json_safe(x) for x in obj)
    elif isinstance(obj, (list, tuple)):
        return [_json_safe(x) for x in obj]
    return obj


# dacite config used everywhere we load — casts lists back to sets
_DACITE_CFG = Config(cast=[set])


# ---------------------------------------------------------------------------
# SM2Stats — spaced repetition per question
# ---------------------------------------------------------------------------

@dataclass
class SM2Stats:
    """
    Per-question spaced repetition state.

    `easiness` starts seeded from the question's static `difficulty`,
    then drifts based on actual performance. This is how difficulty
    (property of the question) integrates with easiness (property of
    the learner's relationship with the question).
    """

    easiness: float = 2.5
    interval_days: float = 1.0
    repetitions: int = 0
    next_review: str = ""  # ISO datetime string

    @classmethod
    def from_question_difficulty(cls, difficulty: float) -> SM2Stats:
        """
        Seed initial easiness from the question's static difficulty.

        difficulty 0.0 (easy)  → easiness 2.5 (long intervals fast)
        difficulty 0.5 (medium)→ easiness 1.9
        difficulty 1.0 (hard)  → easiness 1.3 (short intervals, frequent review)
        """
        initial_ef = 2.5 - (difficulty * 1.2)
        return cls(
            easiness=max(1.3, initial_ef),
            next_review=datetime.now().isoformat(),  # ← field name is next_review
        )

    def update(self, quality: int) -> None:
        """
        Update after a review. quality is 0–5:
          0   = total blackout
          1   = wrong, confident (misconception)
          2   = wrong, but recognized answer when shown
          3   = correct with significant difficulty
          4   = correct after brief hesitation
          5   = instant, perfect recall
        """
        quality = max(0, min(5, quality))

        self.easiness = max(
            1.3,
            self.easiness + 0.1 - (5 - quality) * (0.08 + (5 - quality) * 0.02),
        )

        if quality < 3:
            self.repetitions = 0
            self.interval_days = 1.0
        else:
            if self.repetitions == 0:
                self.interval_days = 1.0
            elif self.repetitions == 1:
                self.interval_days = 6.0
            else:
                self.interval_days *= self.easiness
            self.repetitions += 1

        self.next_review = (
            datetime.now() + timedelta(days=self.interval_days)
        ).isoformat()

    @property
    def is_due(self) -> bool:
        if not self.next_review:  # ← was self.next_view (typo)
            return True
        return datetime.now() >= datetime.fromisoformat(self.next_review)


# ---------------------------------------------------------------------------
# LearnerModel — adaptive difficulty (Birdbrain-lite)
# ---------------------------------------------------------------------------

@dataclass
class LearningHistory:
    difficulty: float
    correct: bool
    theta_after: float


@dataclass
class LearnerModel:
    """
    Estimates the learner's current ability level using an exponential
    moving average of their performance. Used to select questions in
    the zone of proximal development.
    """

    theta: float = 0.3
    alpha: float = 0.15
    history: list[LearningHistory] = field(default_factory=list)

    def update(self, question_difficulty: float, was_correct: bool) -> None:
        outcome = 1.0 if was_correct else 0.0
        self.theta = self.theta + self.alpha * (outcome - self.theta)
        self.theta = max(0.05, min(0.95, self.theta))
        self.history.append(LearningHistory(
            difficulty=question_difficulty,
            correct=was_correct,
            theta_after=self.theta,
        ))

    @property
    def ideal_difficulty_range(self) -> tuple[float, float]:
        """Range where the learner has ~70-85% chance of success."""
        return (max(0.0, self.theta - 0.15), min(1.0, self.theta + 0.15))

    def select_questions(self, candidates: list, count: int = 8) -> list:
        """Pick questions closest to the learner's zone of proximal development."""
        lo, hi = self.ideal_difficulty_range

        ideal = [q for q in candidates if lo <= q.difficulty <= hi]
        rest = [q for q in candidates if q not in ideal]
        rest.sort(key=lambda q: abs(q.difficulty - self.theta))

        pool = ideal + rest
        return pool[:count]


# ---------------------------------------------------------------------------
# LearnerProgress — streaks, XP, levels
# ---------------------------------------------------------------------------

@dataclass
class LearnerProgress:
    """Tracks streaks, XP, and leveling. Pure gamification layer."""

    current_streak: int = 0
    longest_streak: int = 0
    total_xp: int = 0
    last_session_date: str | None = None  # ISO date string or None
    level: int = 1
    xp_for_next_level: int = 100

    XP_CORRECT: int = 10
    XP_PERFECT_LESSON: int = 25
    XP_STREAK_BONUS_PER_DAY: int = 5
    XP_STREAK_BONUS_CAP: int = 50

    def start_session(self) -> dict:
        """Call once at the start of every session. Updates streak."""
        today = date.today().isoformat()

        if not self.last_session_date:
            self.current_streak = 1
        else:
            last = date.fromisoformat(self.last_session_date)
            gap = (date.today() - last).days
            if gap == 1:
                self.current_streak += 1
            elif gap > 1:
                self.current_streak = 1
            # gap == 0: same day, streak unchanged

        # ← These two lines MUST be outside the else block.
        #   Your draft had them indented inside else, so the first
        #   session never recorded last_session_date.
        self.last_session_date = today
        self.longest_streak = max(self.longest_streak, self.current_streak)

        return {
            "streak": self.current_streak,
            "longest_streak": self.longest_streak,
            "level": self.level,
            "total_xp": self.total_xp,
        }

    def award_xp(self, correct: bool, lesson_perfect: bool = False) -> int:
        """Award XP for a single answer. Returns XP earned this call."""
        xp = 0
        if correct:
            xp += self.XP_CORRECT
            xp += min(
                self.current_streak * self.XP_STREAK_BONUS_PER_DAY,
                self.XP_STREAK_BONUS_CAP,
            )
        if lesson_perfect:
            xp += self.XP_PERFECT_LESSON

        self.total_xp += xp

        while self.total_xp >= self.xp_for_next_level:
            self.total_xp -= self.xp_for_next_level
            self.level += 1
            self.xp_for_next_level = int(self.xp_for_next_level * 1.3)

        return xp


# ---------------------------------------------------------------------------
# Confidence + FeedbackEngine
# ---------------------------------------------------------------------------

class Confidence(str, Enum):
    GUESSING = "guessing"
    UNSURE = "unsure"
    CONFIDENT = "confident"
    CERTAIN = "certain"


# Quality 2 = wrong but self-aware ("I wasn't sure" + wrong → recognized
# the answer when shown). Gets a smaller easiness penalty than 0 or 1.
_QUALITY_MAP: dict[tuple[bool, Confidence], int] = {
    (True,  Confidence.CERTAIN):   5,  # instant recall
    (True,  Confidence.CONFIDENT): 4,  # correct, brief hesitation
    (True,  Confidence.UNSURE):    3,  # correct but shaky
    (True,  Confidence.GUESSING):  3,  # guessed right
    (False, Confidence.CERTAIN):   1,  # misconception — confident but wrong
    (False, Confidence.CONFIDENT): 1,  # thought they knew it, didn't
    (False, Confidence.UNSURE):    2,  # wrong but knew they were shaky
    (False, Confidence.GUESSING):  0,  # total blackout
}


@dataclass
class FeedbackEngine:
    """
    Generates feedback adapted to correctness × confidence.

    Key insight from Butler et al. (2008): feedback on LOW-CONFIDENCE
    CORRECT answers produces the biggest retention gains.
    """

    def score_quality(self, correct: bool, confidence: Confidence) -> int:
        return _QUALITY_MAP.get((correct, confidence), 1)

    def generate(self, question, correct: bool, confidence: Confidence) -> dict:
        quality = self.score_quality(correct, confidence)
        explanation = getattr(question, "explanation", "")
        hint = getattr(question, "hint", "")

        if correct and confidence in (Confidence.GUESSING, Confidence.UNSURE):
            # Low confidence + correct → this is where learning happens
            return {
                "message": "Correct — here's why, so it sticks next time.",
                "show_explanation": True,
                "explanation": explanation,
                "quality": quality,
            }
        elif correct:
            # High confidence + correct → brief praise, move on
            return {
                "message": "Correct!",
                "show_explanation": False,
                "quality": quality,
            }
        elif not correct and confidence == Confidence.CERTAIN:
            # Confident but wrong → address the misconception gently (quality 1)
            return {
                "message": "Not quite — this is a common mix-up.",
                "show_explanation": True,
                "explanation": explanation,
                "hint": hint,
                "quality": quality,
            }
        elif not correct and confidence in (Confidence.UNSURE, Confidence.CONFIDENT):
            # Wrong but partially aware → "you were close" (quality 2 or 1)
            return {
                "message": "Not this time, but you were on the right track.",
                "show_explanation": True,
                "explanation": explanation,
                "hint": hint,
                "quality": quality,
            }
        else:
            # Guessing + wrong → total blank (quality 0)
            return {
                "message": "No worries — this one's tricky. Here's how it works.",
                "show_explanation": True,
                "explanation": explanation,
                "hint": hint,
                "quality": quality,
            }

    def session_praise(self, correct_count: int, total: int) -> str:
        """Effort-based praise (Dweck, 2007) — praise work, not talent."""
        if total == 0:
            return "Every attempt strengthens your understanding. You've got this."
        ratio = correct_count / total
        if ratio >= 1.0:
            return "Perfect session — your practice is clearly paying off."
        elif ratio >= 0.8:
            return f"Great effort! You tackled {total} questions and nailed most of them."
        elif ratio >= 0.6:
            return "You're building solid foundations. Keep at it!"
        else:
            return "Every attempt strengthens your understanding. You've got this."


# ---------------------------------------------------------------------------
# LessonProgress — replaces Lesson.got_correct / got_incorrect / status
# ---------------------------------------------------------------------------

@dataclass
class LessonProgress:
    """
    Per-lesson learner tracking. All of this used to live on the Course
    object (Lesson.got_correct, Lesson.got_incorrect, Lesson.status).
    Now it lives here so the Course JSON is fully read-only.
    """

    correct_indices: set[int] = field(default_factory=set)
    incorrect_indices: set[int] = field(default_factory=set)
    status: str = "locked"  # "locked" | "available" | "completed"

    def record_correct(self, question_idx: int) -> None:
        self.correct_indices.add(question_idx)

    def record_incorrect(self, question_idx: int) -> None:
        self.incorrect_indices.add(question_idx)

    @property
    def total_attempted(self) -> int:
        return len(self.correct_indices | self.incorrect_indices)

    @property
    def accuracy(self) -> float:
        attempted = self.total_attempted
        if attempted == 0:
            return 0.0
        return len(self.correct_indices) / attempted

    def is_mistake(self, question_idx: int) -> bool:
        """True if answered incorrectly and NOT yet answered correctly."""
        return question_idx in self.incorrect_indices and question_idx not in self.correct_indices


# ---------------------------------------------------------------------------
# FullLearnerState — the single JSON file
# ---------------------------------------------------------------------------

COMPLETION_THRESHOLD = 0.70


@dataclass
class FullLearnerState:
    """
    ALL per-learner runtime state → single JSON file.

    Contains:
    - learner_model:    adaptive difficulty / ability estimate
    - progress:         streaks, XP, level
    - review_states:    SM2 spaced repetition per question
    - lesson_progress:  correctness tracking + completion status per lesson

    The Course JSON is NEVER mutated.
    """

    learner_model: LearnerModel = field(default_factory=LearnerModel)
    progress: LearnerProgress = field(default_factory=LearnerProgress)
    review_states: dict[str, dict[int, SM2Stats]] = field(default_factory=dict)
    # review_states: { lesson_id → { question_index → SM2Stats } }
    lesson_progress: dict[str, LessonProgress] = field(default_factory=dict)
    # lesson_progress: { lesson_id → LessonProgress }

    # ---- SM2 helpers ----

    def get_sm2(self, lesson_id: str, question_idx: int, difficulty: float) -> SM2Stats:
        """Get or create SM2Stats for a specific question."""
        lesson_reviews = self.review_states.setdefault(lesson_id, {})
        existing = lesson_reviews.get(question_idx)
        if existing:
            return existing
        new = SM2Stats.from_question_difficulty(difficulty)
        lesson_reviews[question_idx] = new
        return new

    def save_sm2(self, lesson_id: str, question_idx: int, stats: SM2Stats) -> None:
        self.review_states.setdefault(lesson_id, {})[question_idx] = stats

    # ---- Lesson progress helpers ----

    def get_lesson_progress(self, lesson_id: str) -> LessonProgress:
        """Get or create LessonProgress for a lesson."""
        if lesson_id not in self.lesson_progress:
            self.lesson_progress[lesson_id] = LessonProgress()
        return self.lesson_progress[lesson_id]

    def update_lesson_statuses(self, course: Course) -> None:
        """
        Linear unlock: first lesson always available. Each subsequent
        lesson unlocks when the previous one is completed (≥70% accuracy,
        all questions attempted).
        """
        for i, lesson in enumerate(course.lessons):
            lp = self.get_lesson_progress(lesson.id)

            if i == 0 and lp.status == "locked":
                lp.status = "available"

            if lp.status == "available":
                total = len(lesson.questions)
                if lp.total_attempted >= total and total > 0:
                    if lp.accuracy >= COMPLETION_THRESHOLD:
                        lp.status = "completed"

            if i > 0:
                prev_lp = self.get_lesson_progress(course.lessons[i - 1].id)
                if prev_lp.status == "completed" and lp.status == "locked":
                    lp.status = "available"

    # ---- Single-file serialization with asdict + dacite ----

    def save(self, path: Path) -> None:
        """Save entire learner state to a single JSON file."""
        # asdict() recursively converts all dataclasses to dicts.
        # _json_safe() converts sets → sorted lists for JSON.
        # dict keys that are ints get stringified by json.dumps automatically.
        data = _json_safe(asdict(self))
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> FullLearnerState:
        """Load learner state from a single JSON file."""
        if not path.exists():
            return cls()

        data = json.loads(path.read_text(encoding="utf-8"))

        # review_states keys are stringified ints in JSON — convert back
        if "review_states" in data:
            data["review_states"] = {
                lid: {int(qi): stats for qi, stats in qs.items()}
                for lid, qs in data["review_states"].items()
            }

        # dacite reconstructs all nested dataclasses.
        # Config(cast=[set]) converts lists back to sets (for LessonProgress).
        return from_dict(data_class=cls, data=data, config=_DACITE_CFG)
```

**`learner_state.py` is now complete.** It uses `asdict()` for saving and `dacite.from_dict()` for loading — no custom serialization methods on any class.

### How serialization works

```
Save:  FullLearnerState → asdict() → _json_safe() → json.dumps() → file
Load:  file → json.loads() → fix int keys → dacite.from_dict() → FullLearnerState
```

The `_json_safe` helper handles the one thing `asdict()` doesn't: converting `set` to `list` for JSON. On load, `dacite`'s `Config(cast=[set])` converts them back. Everything else — nested dataclasses, enums, strings, numbers — round-trips automatically.

### A note on `review_states` typing

In the previous guide, `review_states` was `dict[str, dict[int, dict]]` — a dict of raw dicts. Now it's `dict[str, dict[int, SM2Stats]]` — actual dataclass instances. This is cleaner: `get_sm2` returns a live `SM2Stats` object you can mutate directly, and `asdict()` handles the serialization automatically. No intermediate dict conversion needed.

### What the JSON file looks like

```json
{
  "learner_model": {
    "theta": 0.48,
    "alpha": 0.15,
    "history": [
      {"difficulty": 0.2, "correct": true, "theta_after": 0.41},
      {"difficulty": 0.5, "correct": false, "theta_after": 0.35}
    ]
  },
  "progress": {
    "current_streak": 3,
    "longest_streak": 5,
    "total_xp": 847,
    "last_session_date": "2026-03-31",
    "level": 4,
    "xp_for_next_level": 220,
    "XP_CORRECT": 10,
    "XP_PERFECT_LESSON": 25,
    "XP_STREAK_BONUS_PER_DAY": 5,
    "XP_STREAK_BONUS_CAP": 50
  },
  "review_states": {
    "lesson-id-abc": {
      "0": {
        "easiness": 2.36,
        "interval_days": 6.0,
        "repetitions": 2,
        "next_review": "2026-04-06T14:30:00"
      },
      "3": {
        "easiness": 1.7,
        "interval_days": 1.0,
        "repetitions": 0,
        "next_review": "2026-04-01T09:00:00"
      }
    }
  },
  "lesson_progress": {
    "lesson-id-abc": {
      "correct_indices": [0, 1, 2, 4, 5],
      "incorrect_indices": [3, 6],
      "status": "completed"
    },
    "lesson-id-def": {
      "correct_indices": [0, 1],
      "incorrect_indices": [2],
      "status": "available"
    }
  }
}
```

> Note: `asdict()` also serializes the constant fields on `LearnerProgress` (like `XP_CORRECT: 10`). This is harmless — dacite ignores extra fields and they round-trip cleanly. If you want to exclude them, make them class variables instead of dataclass fields (move them outside `__init__` by not giving them a `Field`). But it's not worth the effort.

---

## Step 2: Modify `quiz_creator.py`

### 2.1 — Add `concept_tag` to every question type

For **each** of the seven question classes, add this field right after `difficulty`:

```python
concept_tag: str = Field(
    default="general",
    description="A short tag (2-5 words) identifying the core concept "
    "this question tests. E.g., 'spaced repetition', 'implicit learning'. "
    "Used for tracking coverage across the course.",
)
```

### 2.2 — Update generation prompts

In `QuizCreator.__init__`, append this to **every** prompt string:

```python
"- Assign a concept_tag: a 2-5 word label for the core concept tested (e.g., 'spaced repetition', 'embodied cognition')\n"
```

### 2.3 — Add scaffolding and chunking functions

At the **top** of `quiz_creator.py` (outside the class):

```python
_TYPE_ORDER = {
    "TrueFalseQuestion": 1,
    "MultipleChoiceQuestion": 2,
    "MatchingQuestion": 3,
    "SortingQuestion": 4,
    "FillInBlankQuestion": 5,
    "OrderingQuestion": 6,
    "FreeRecallQuestion": 7,
}

MAX_QUESTIONS_PER_LESSON = 8


def scaffold_questions(questions: list) -> list:
    """Receptive types first, productive last. Easy before hard within type."""
    def key(q):
        return (_TYPE_ORDER.get(type(q).__name__, 99), getattr(q, "difficulty", 0.5))
    return sorted(questions, key=key)


def chunk_questions(questions: list, max_per: int = MAX_QUESTIONS_PER_LESSON) -> list[list]:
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
```

### 2.4 — Modify `create_course_for_pdf`

Find where you do `course.lessons.append(Lesson(...))`. Replace with:

```python
questions = scaffold_questions(questions)
question_chunks = chunk_questions(questions)

for chunk_idx, chunk in enumerate(question_chunks):
    chunk = scaffold_questions(chunk)

    course.lessons.append(
        Lesson(
            id=str(uuid7()),
            summary=summary if chunk_idx == 0 else f"{summary} (continued)",
            questions=chunk,
            got_correct=[],
            got_incorrect=[],
            pages=[str(t[0]) for t in img_paths],
            page_nums=group_info.page_nums,
        )
    )
```

---

## Step 3: Do NOT Modify Your Data Models

Your `Lesson` and `Course` models stay exactly as they are. `got_correct`, `got_incorrect`, and `status` still exist on the Pydantic models for schema compatibility, but `quiz_handler.py` never reads or writes them. All learner tracking goes through `FullLearnerState`.

---

## Step 4: Build the Session Engine in `quiz_handler.py`

### 4.1 — Imports

```python
from pathlib import Path

from quiz_creator import Course, Lesson
from learner_state import (
    SM2Stats,
    LearnerModel,
    LearnerProgress,
    LessonProgress,
    FullLearnerState,
    FeedbackEngine,
    Confidence,
)
```

### 4.2 — `get_due_questions`

```python
def get_due_questions(
    lesson: Lesson, state: FullLearnerState
) -> list[tuple[int, object]]:
    """Return (index, question) for all due/unseen questions."""
    due = []
    for i, q in enumerate(lesson.questions):
        difficulty = getattr(q, "difficulty", 0.5)
        sm2 = state.get_sm2(lesson.id, i, difficulty)
        if sm2.is_due:
            due.append((i, q))
    return due
```

### 4.3 — `build_session`

```python
_TYPE_ORDER = {
    "TrueFalseQuestion": 1, "MultipleChoiceQuestion": 2,
    "MatchingQuestion": 3, "SortingQuestion": 4,
    "FillInBlankQuestion": 5, "OrderingQuestion": 6,
    "FreeRecallQuestion": 7,
}


def build_session(
    lesson: Lesson,
    state: FullLearnerState,
    max_questions: int = 8,
) -> list[tuple[int, object]]:
    """
    1. Due questions (spaced repetition)
    2. Adaptive difficulty filter (zone of proximal development)
    3. Scaffold ordering (receptive → productive)
    """
    lp = state.get_lesson_progress(lesson.id)
    due = get_due_questions(lesson, state)

    if not due:
        if lp.status != "completed":
            due = [(i, q) for i, q in enumerate(lesson.questions)]
        else:
            return []

    if len(due) > max_questions:
        questions_only = [q for _, q in due]
        selected_qs = state.learner_model.select_questions(questions_only, max_questions)
        due = [(i, q) for i, q in due if q in selected_qs]

    def sort_key(pair):
        _, q = pair
        return (_TYPE_ORDER.get(type(q).__name__, 99), getattr(q, "difficulty", 0.5))

    due.sort(key=sort_key)
    return due
```

### 4.4 — `build_review_session`

```python
def build_review_session(
    course: Course,
    state: FullLearnerState,
    max_questions: int = 12,
) -> list[tuple[str, int, object]]:
    """
    Interleaved review across all completed lessons.
    Returns (lesson_id, question_index, question).
    Mistakes weighted 2× for selection priority.
    """
    candidates = []
    for lesson in course.lessons:
        lp = state.get_lesson_progress(lesson.id)
        if lp.status != "completed":
            continue
        for i, q in enumerate(lesson.questions):
            difficulty = getattr(q, "difficulty", 0.5)
            sm2 = state.get_sm2(lesson.id, i, difficulty)
            if sm2.is_due:
                priority = 2.0 if lp.is_mistake(i) else 1.0
                candidates.append((lesson.id, i, q, priority))

    if not candidates:
        return []

    if len(candidates) <= max_questions:
        selected = [(lid, qi, q) for lid, qi, q, _ in candidates]
    else:
        weights = [c[3] for c in candidates]
        chosen = random.choices(candidates, weights=weights, k=max_questions)
        selected = [(lid, qi, q) for lid, qi, q, _ in chosen]

    random.shuffle(selected)
    return selected
```

### 4.5 — `process_answer`

```python
def process_answer(
    lesson: Lesson,
    question_idx: int,
    question,
    was_correct: bool,
    confidence: Confidence,
    state: FullLearnerState,
    feedback_engine: FeedbackEngine,
) -> dict:
    """
    Process one answer. Updates ONLY FullLearnerState.
    The Course object is never touched.
    """
    # 1. Feedback + quality score
    fb = feedback_engine.generate(question, was_correct, confidence)
    quality = fb["quality"]

    # 2. SM2 update
    difficulty = getattr(question, "difficulty", 0.5)
    sm2 = state.get_sm2(lesson.id, question_idx, difficulty)
    sm2.update(quality)
    # No need for save_sm2 — get_sm2 returned the live object stored in
    # state.review_states, so mutating it updates the state directly.

    # 3. Ability model update
    state.learner_model.update(difficulty, was_correct)

    # 4. XP
    xp = state.progress.award_xp(correct=was_correct)

    # 5. Lesson progress (in state, NOT on course)
    lp = state.get_lesson_progress(lesson.id)
    if was_correct:
        lp.record_correct(question_idx)
    else:
        lp.record_incorrect(question_idx)

    return {
        "feedback": fb,
        "xp_earned": xp,
        "was_correct": was_correct,
        "new_ability": state.learner_model.theta,
        "next_review": sm2.next_review,
    }
```

> **Note on `get_sm2` / `save_sm2`:** Because `review_states` now stores live `SM2Stats` objects (not dicts), `get_sm2` returns a reference to the actual object in the dict. Calling `sm2.update(quality)` mutates it in place — the change is already reflected in `state.review_states`. You don't strictly need `save_sm2` anymore. It's still there for cases where you create a brand new `SM2Stats` outside of `get_sm2` and need to insert it, like in the mistake-resurfacing loop.

---

## Step 5: Rewrite `serve_course`

```python
def serve_course(course: Course, state_path: Path) -> None:
    """
    Main entry point.

    course:     READ-ONLY. Never mutated.
    state_path: Single JSON file for ALL learner state.
    """

    # ---- 1. LOAD ----
    state = FullLearnerState.load(state_path)
    feedback_engine = FeedbackEngine()

    # ---- 2. INITIALIZE SESSION ----
    session_info = state.progress.start_session()
    state.update_lesson_statuses(course)

    show_streak(session_info)  # YOUR UI

    # ---- 3. MAIN LOOP ----
    while True:

        available = [
            (i, l) for i, l in enumerate(course.lessons)
            if state.get_lesson_progress(l.id).status == "available"
        ]
        completed = [
            (i, l) for i, l in enumerate(course.lessons)
            if state.get_lesson_progress(l.id).status == "completed"
        ]

        action = prompt_action(available, completed)  # YOUR UI
        # Returns: ("lesson", idx) | ("review", None) | ("quit", None)

        if action[0] == "quit":
            break

        # --- LESSON MODE ---
        if action[0] == "lesson":
            lesson = course.lessons[action[1]]
            session = build_session(lesson, state)

            if not session:
                show_message("Nothing to review in this lesson right now!")
                continue

            correct_count = 0
            mistakes = []

            for question_idx, question in session:
                user_answer = present_question(question)           # YOUR UI
                was_correct = check_answer(question, user_answer)  # YOUR LOGIC
                confidence = ask_confidence()                      # YOUR UI

                result = process_answer(
                    lesson, question_idx, question,
                    was_correct, confidence,
                    state, feedback_engine,
                )

                show_feedback(result["feedback"])
                show_xp(result["xp_earned"])

                if was_correct:
                    correct_count += 1
                else:
                    mistakes.append((question_idx, question))

            # --- RESURFACE MISTAKES ---
            if mistakes:
                show_message("Let's revisit the ones you missed...")
                for question_idx, question in mistakes:
                    user_answer = present_question(question)
                    was_correct = check_answer(question, user_answer)

                    if was_correct:
                        sm2 = state.get_sm2(
                            lesson.id, question_idx,
                            getattr(question, "difficulty", 0.5),
                        )
                        sm2.update(3)  # correct with difficulty
                        state.get_lesson_progress(lesson.id).record_correct(question_idx)
                        correct_count += 1

                    show_feedback(
                        feedback_engine.generate(question, was_correct, Confidence.UNSURE)
                    )

            # --- END-OF-LESSON ---
            praise = feedback_engine.session_praise(correct_count, len(session))
            show_lesson_complete(praise, correct_count, len(session))

            if correct_count == len(session) and not mistakes:
                bonus = state.progress.award_xp(correct=False, lesson_perfect=True)
                show_xp(bonus, label="Perfect lesson bonus!")

        # --- REVIEW MODE ---
        elif action[0] == "review":
            review_items = build_review_session(course, state)
            if not review_items:
                show_message("Nothing to review yet — keep learning!")
                continue

            correct_count = 0
            for lesson_id, question_idx, question in review_items:
                lesson = next(l for l in course.lessons if l.id == lesson_id)

                user_answer = present_question(question)
                was_correct = check_answer(question, user_answer)
                confidence = ask_confidence()

                result = process_answer(
                    lesson, question_idx, question,
                    was_correct, confidence,
                    state, feedback_engine,
                )
                show_feedback(result["feedback"])
                show_xp(result["xp_earned"])
                if was_correct:
                    correct_count += 1

            praise = feedback_engine.session_praise(correct_count, len(review_items))
            show_lesson_complete(praise, correct_count, len(review_items))

        # --- UPDATE STATUSES ---
        state.update_lesson_statuses(course)

    # ---- 4. SAVE ----
    state.save(state_path)
```

---

## Step 6: Verification Checklist

### Serialization
- [ ] `state.save(path)` produces valid JSON (no `set` errors, no dataclass objects)
- [ ] `FullLearnerState.load(path)` reconstructs all nested dataclasses (`SM2Stats`, `LearningHistory`, `LessonProgress`, etc.)
- [ ] Round-trip: `save → load → save` produces identical JSON
- [ ] `review_states` dict keys survive as ints after load (not strings)
- [ ] `LessonProgress.correct_indices` comes back as a `set`, not a `list`
- [ ] Course JSON is never modified

### Quality scores (the 0–5 scale)
- [ ] Guessing + wrong → quality 0
- [ ] Certain + wrong → quality 1
- [ ] Unsure + wrong → quality 2 (the fix)
- [ ] Guessing/Unsure + correct → quality 3
- [ ] Confident + correct → quality 4
- [ ] Certain + correct → quality 5
- [ ] Quality 2 still resets interval to 1 (quality < 3) but easiness drops less than quality 0

### Learn by Doing
- [ ] Session ordered: true/false → MCQ → matching → sorting → fill-blank → ordering → free-recall
- [ ] Within same type, lower difficulty first
- [ ] Lessons ≤ 8 questions

### Personalized Learning
- [ ] `SM2Stats` seeded from question `difficulty` on first encounter
- [ ] 3 consecutive correct → intervals: 1 → 6 → ~15 days
- [ ] Wrong answer → interval resets to 1
- [ ] `theta` rises on correct, falls on wrong

### Stay Motivated
- [ ] Streak increments for consecutive days, resets on skip
- [ ] First session records `last_session_date` (the bug fix)
- [ ] XP awarded with streak bonus
- [ ] Lessons unlock linearly via `LessonProgress.status`

### Feel the Delight
- [ ] Low-confidence correct → full explanation
- [ ] High-confidence correct → brief "Correct!"
- [ ] Unsure + wrong → "on the right track" (quality 2)
- [ ] Certain + wrong → "common mix-up" (quality 1)
- [ ] Guessing + wrong → "this one's tricky" (quality 0)
- [ ] Mistakes resurface at end of lesson

---

## File Summary

| File | Role | Changes |
|---|---|---|
| `quiz_creator.py` | Generate courses (read-only output) | Add `concept_tag`, update prompts, add `scaffold_questions()` + `chunk_questions()`, modify `create_course_for_pdf` |
| `learner_state.py` | **New.** All per-learner state | `SM2Stats`, `LearningHistory`, `LearnerModel`, `LearnerProgress`, `Confidence`, `FeedbackEngine`, `LessonProgress`, `FullLearnerState`. Uses `asdict()` + `dacite.from_dict()` for serialization. |
| `quiz_handler.py` | Serve questions | `get_due_questions()`, `build_session()`, `build_review_session()`, `process_answer()`, rewritten `serve_course()` |

### Data flow

```
┌─────────────────────────────────────────────────────────┐
│  quiz_creator.py                                        │
│  PDF → course.json (read-only after this point)         │
└────────────────────────┬────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────┐
│  quiz_handler.py                                        │
│  serve_course(course, state_path)                       │
│                                                         │
│  Reads:          course.json       (content, immutable) │
│  Reads + Writes: learner_state.json (single file)       │
│                                                         │
│  Serialization:                                         │
│    Save: asdict() → _json_safe() → json.dumps()         │
│    Load: json.loads() → fix int keys → dacite.from_dict │
│                                                         │
│  ┌───────────────────────────────────────────────────┐  │
│  │ learner_state.json                                │  │
│  │  ├── learner_model   (ability estimate)           │  │
│  │  ├── progress        (streak, XP, level)          │  │
│  │  ├── review_states   (SM2 per question)           │  │
│  │  └── lesson_progress (correct/incorrect/status)   │  │
│  └───────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────┘
```

One course file (content). One learner file (state). `asdict` out, `dacite` in. Nothing else.
