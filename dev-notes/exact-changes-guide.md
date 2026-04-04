# Exact Changes — File by File

---

## File 1: `quiz_creator.py`

5 changes. All small.

---

### Change 1.1 — Fix `scaffold_questions` (missing `@staticmethod`)

It's defined inside the class without `self`, so Python treats the first argument (`questions`) as `self` and crashes.

**Find this (around line 425):**
```python
    def scaffold_questions(questions: list[Question]) -> list[Question]:
```

**Replace with:**
```python
    @staticmethod
    def scaffold_questions(questions: list[Question]) -> list[Question]:
```

---

### Change 1.2 — Fix `chunk_questions` (missing `@staticmethod`)

Same problem.

**Find this (around line 431):**
```python
    def chunk_questions(questions: list[Question], max_per: int = 8):
```

**Replace with:**
```python
    @staticmethod
    def chunk_questions(questions: list[Question], max_per: int = 8) -> list[list[Question]]:
```

---

### Change 1.3 — Fix `chunk_questions` syntax error

`= dict[str, list] = {}` is invalid Python. It's a type annotation, not an assignment.

**Find this (inside `chunk_questions`):**
```python
        by_type = dict[str, list] = {}
```

**Replace with:**
```python
        by_type: dict[str, list] = {}
```

---

### Change 1.4 — Fix `chunk_questions` wrong `else` placement

The `else: del type_queues[t]` is currently paired with `if len(current) >= max_per`. It should be paired with `if type_queues[t]` — meaning "if this type's queue is empty, remove it."

**Find this entire block (inside `chunk_questions`):**
```python
        while any(type_queues.values()):
            for t in list(type_queues.keys()):
                if type_queues[t]:
                    current.append(type_queues[t].pop(0))
                    if len(current) >= max_per:
                        chunks.append(current)
                        current = []
                    else:
                        del type_queues[t]
```

**Replace with:**
```python
        while any(type_queues.values()):
            for t in list(type_queues.keys()):
                if type_queues[t]:
                    current.append(type_queues[t].pop(0))
                    if len(current) >= max_per:
                        chunks.append(current)
                        current = []
                else:
                    del type_queues[t]
```

The only difference is the indentation of `else`. It moves left by one level.

---

### Change 1.5 — Fix typo in `create_course_for_pdf`

Missing 's' at the end.

**Find this (around line 604):**
```python
                chunk = self.scaffold_question(chunk)
```

**Replace with:**
```python
                chunk = self.scaffold_questions(chunk)
```

---

## File 2: `learner_state.py`

Full rewrite from dataclass to BaseModel. Replace the entire file contents with the corrected version below. The numbered comments mark every fix and TODO implementation.

```python
from __future__ import annotations

from datetime import datetime, timedelta, date
from enum import Enum
from pathlib import Path
from textwrap import dedent

from llama_index.core import Settings
from pydantic import BaseModel, Field

from quiz_creator import Question, Course


# ======================================================================
# SM2Stats
# ======================================================================

class SM2Stats(BaseModel):                          # FIX: was @dataclass
    easiness: float = 2.5
    interval_days: float = 1.0
    repetitions: int = 0
    next_review: str = ""

    @classmethod
    def from_question_difficulty(cls, difficulty: float) -> SM2Stats:
        initial_ef = 2.5 - (difficulty * 1.2)
        return cls(
            easiness=max(1.3, initial_ef),           # FIX: was missing max()
            next_review=datetime.now().isoformat(),   # FIX: was next_review_iso=
        )

    def update(self, quality: int) -> None:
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
        if not self.next_review:
            return True
        return datetime.now() >= datetime.fromisoformat(self.next_review)
        #                                              FIX: was self.next_view


# ======================================================================
# LearnerModel
# ======================================================================

class LearningHistory(BaseModel):                   # FIX: was @dataclass
    difficulty: float
    correct: bool
    theta_after: float


class LearnerModel(BaseModel):                      # FIX: was @dataclass
    theta: float = 0.3
    alpha: float = 0.15
    history: list[LearningHistory] = Field(default_factory=list)
    #                                       FIX: was field() → Field()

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
        return (max(0.0, self.theta - 0.15), min(1.0, self.theta + 0.15))

    def select_questions(self, candidates: list, count: int = 8) -> list:
        lo, hi = self.ideal_difficulty_range
        ideal = [q for q in candidates if lo <= q.difficulty <= hi]
        rest = [q for q in candidates if q not in ideal]
        rest.sort(key=lambda q: abs(q.difficulty - self.theta))
        return (ideal + rest)[:count]


# ======================================================================
# LearnerProgress
# ======================================================================

class LearnerProgress(BaseModel):                   # FIX: was @dataclass
    current_streak: int = 0
    longest_streak: int = 0
    total_xp: int = 0
    last_session_date: str | None = None
    level: int = 1
    xp_for_next_level: int = 100

    XP_CORRECT: int = 10
    XP_PERFECT_LESSON: int = 25
    XP_STREAK_BONUS_PER_DAY: int = 5
    XP_STREAK_BONUS_CAP: int = 50

    def start_session(self) -> dict:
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

        # FIX: These two lines were indented inside the else block.
        #      First session never recorded last_session_date.
        self.last_session_date = today
        self.longest_streak = max(self.longest_streak, self.current_streak)

        return {
            "streak": self.current_streak,
            "longest_streak": self.longest_streak,
            "level": self.level,
            "total_xp": self.total_xp,
        }

    def award_xp(self, correct: bool, lesson_perfect: bool = False) -> int:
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


# ======================================================================
# Confidence + Feedback + FeedbackEngine
# ======================================================================

class Confidence(str, Enum):
    GUESSING = "guessing"
    UNSURE = "unsure"
    CONFIDENT = "confident"
    CERTAIN = "certain"


QUALITY_MAP: dict[tuple[bool, Confidence], int] = {
    (True,  Confidence.CERTAIN):   5,
    (True,  Confidence.CONFIDENT): 4,
    (True,  Confidence.UNSURE):    3,
    (True,  Confidence.GUESSING):  3,
    (False, Confidence.CERTAIN):   1,
    (False, Confidence.CONFIDENT): 1,
    (False, Confidence.UNSURE):    2,  # FIX: quality 2 was missing entirely
    (False, Confidence.GUESSING):  0,
}


class Feedback(BaseModel):
    """Returned by FeedbackEngine.generate()."""
    message: str
    show_explanation: bool
    explanation: str = ""
    hint: str = ""
    quality: int


# Templates: (correct, confidence_bucket) → (message, show_explanation)
_TEMPLATES = {
    (True,  "low"):     ("Correct — here's why, so it sticks next time.", True),
    (True,  "high"):    ("Correct!", False),
    (False, "certain"): ("Not quite — this is a common mix-up.", True),
    (False, "mid"):     ("Not this time, but you were on the right track.", True),
    (False, "low"):     ("No worries — this one's tricky. Here's how it works.", True),
}


def _bucket(confidence: Confidence, correct: bool) -> str:
    if correct:
        return "low" if confidence in (Confidence.GUESSING, Confidence.UNSURE) else "high"
    if confidence == Confidence.CERTAIN:
        return "certain"
    if confidence in (Confidence.UNSURE, Confidence.CONFIDENT):
        return "mid"
    return "low"


class FeedbackEngine:
    """
    TODO implemented: LLM grader + returns Feedback BaseModel.

    generate() uses rule-based quality scoring (instant) and
    LLM-generated explanations (when show_explanation=True),
    falling back to the question's built-in explanation.

    session_praise() uses LLM for unique praise, falling back
    to canned templates.
    """

    def score_quality(self, correct: bool, confidence: Confidence) -> int:
        return QUALITY_MAP.get((correct, confidence), 1)

    def generate(self, question: Question, correct: bool, confidence: Confidence) -> Feedback:
        quality = self.score_quality(correct, confidence)
        b = _bucket(confidence, correct)
        message, show_explanation = _TEMPLATES[(correct, b)]

        explanation = ""
        hint = ""
        if show_explanation:
            explanation = self._llm_explanation(question, correct, confidence)
            hint = getattr(question, "hint", "")

        return Feedback(
            message=message,
            show_explanation=show_explanation,
            explanation=explanation,
            hint=hint,
            quality=quality,
        )

    def _llm_explanation(self, question: Question, correct: bool, confidence: Confidence) -> str:
        """LLM-personalized explanation. Falls back to question.explanation."""
        builtin = getattr(question, "explanation", "")
        try:
            prompt = dedent(f"""\
                A learner just answered a question {"correctly" if correct else "incorrectly"}.
                Their confidence was: {confidence.value}.

                Question context: {question.context}
                Built-in explanation: {builtin}

                Write a 1-2 sentence explanation that helps them understand
                the concept. Be encouraging and concise. Do not repeat the
                question. Just give the explanation, nothing else.""")
            response = Settings.llm.complete(prompt)
            text = response.text.strip()
            return text if text else builtin
        except Exception:
            return builtin

    def session_praise(self, correct_count: int, total: int) -> str:
        """LLM-generated praise. Falls back to canned templates."""
        if total == 0:
            return "Every attempt strengthens your understanding. You've got this."
        ratio = correct_count / total
        try:
            prompt = dedent(f"""\
                A learner just finished a study session.
                They got {correct_count} out of {total} questions correct ({ratio:.0%}).

                Write a single sentence of effort-based encouragement
                (praise the work, not the talent). Be warm and specific
                to their score. Just the sentence, nothing else.""")
            response = Settings.llm.complete(prompt)
            text = response.text.strip()
            if text:
                return text
        except Exception:
            pass
        # Fallback
        if ratio >= 1.0:
            return "Perfect session — your practice is clearly paying off."
        elif ratio >= 0.8:
            return f"Great effort! You tackled {total} questions and nailed most of them."
        elif ratio >= 0.6:
            return "You're building solid foundations. Keep at it!"
        else:
            return "Every attempt strengthens your understanding. You've got this."


# ======================================================================
# LessonProgress
# ======================================================================

class LessonProgress(BaseModel):                    # FIX: was @dataclass
    correct_indices: set[int] = Field(default_factory=set)
    incorrect_indices: set[int] = Field(default_factory=set)
    status: str = "locked"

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
        return question_idx in self.incorrect_indices and question_idx not in self.correct_indices


# ======================================================================
# ProcessResult — returned by process_answer()
# ======================================================================

class ProcessResult(BaseModel):
    feedback: Feedback
    xp_earned: int
    was_correct: bool
    new_ability: float
    next_review: str


# ======================================================================
# FullLearnerState — the single JSON file
# ======================================================================

COMPLETION_THRESHOLD = 0.70


class FullLearnerState(BaseModel):                  # FIX: was @dataclass
    learner_model: LearnerModel = Field(default_factory=LearnerModel)
    progress: LearnerProgress = Field(default_factory=LearnerProgress)
    review_states: dict[str, dict[int, SM2Stats]] = Field(default_factory=dict)
    lesson_progress: dict[str, LessonProgress] = Field(default_factory=dict)

    def get_sm2(self, lesson_id: str, question_idx: int, difficulty: float) -> SM2Stats:
        lesson_reviews = self.review_states.setdefault(lesson_id, {})
        existing = lesson_reviews.get(question_idx)
        if existing:
            return existing
        new = SM2Stats.from_question_difficulty(difficulty)
        lesson_reviews[question_idx] = new
        return new

    def get_lesson_progress(self, lesson_id: str) -> LessonProgress:
        if lesson_id not in self.lesson_progress:
            self.lesson_progress[lesson_id] = LessonProgress()
        return self.lesson_progress[lesson_id]

    def update_lesson_statuses(self, course: Course) -> None:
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

    # TODO implemented: save/load via Pydantic (no dacite, no asdict)
    def save(self, path: Path) -> None:
        path.write_text(self.model_dump_json(indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> FullLearnerState:
        if not path.exists():
            return cls()
        return cls.model_validate_json(path.read_text(encoding="utf-8"))
```

---

## File 3: `quiz_handler.py`

13 changes. I'll go through each one in order of where they appear in the file.

---

### Change 3.1 — Add `ProcessResult` to imports

**Find this:**
```python
from learner_state import (
    SM2Stats,
    LearnerModel,
    LearnerProgress,
    LessonProgress,
    FullLearnerState,
    FeedbackEngine,
    Confidence
)
```

**Replace with:**
```python
from learner_state import (
    SM2Stats,
    LearnerModel,
    LearnerProgress,
    LessonProgress,
    FullLearnerState,
    FeedbackEngine,
    Feedback,
    ProcessResult,
    Confidence,
)
```

---

### Change 3.2 — Fix extra argument in `get_due_questions`

There's an extra `i` in the `get_sm2` call.

**Find this:**
```python
        sm2 = state.get_sm2(lesson.id, i, i, difficulty)
```

**Replace with:**
```python
        sm2 = state.get_sm2(lesson.id, i, question.difficulty)
```

(Also drop the separate `difficulty = question.difficulty` line above it if present — we inline it.)

---

### Change 3.3 — Add adaptive difficulty filtering to `build_session`

After the `if not due` block, before the `sort_key`, there's no filtering. Add it.

**Find this:**
```python
    if not due:
        if lp.status != "completed":
            due = [(i, q) for i, q in enumerate(lesson.questions)]
        else:
            return []
    
    def sort_key(pair):
```

**Replace with:**
```python
    if not due:
        if lp.status != "completed":
            due = [(i, q) for i, q in enumerate(lesson.questions)]
        else:
            return []

    # Adaptive difficulty filtering
    if len(due) > max_questions:
        questions_only = [q for _, q in due]
        selected_qs = state.learner_model.select_questions(
            questions_only, max_questions
        )
        due = [(i, q) for i, q in due if q in selected_qs]

    def sort_key(pair):
```

---

### Change 3.4 — Fix `build_review_session` (selection logic inside loop + missing shuffle)

The `if not candidates` block and the selection logic are inside the `for lesson` loop. They need to be outside it.

**Replace the entire `build_review_session` function with:**
```python
def build_review_session(
    course: Course,
    state: FullLearnerState,
    max_questions: int = 12,
) -> list[tuple[str, int, Question]]:
    candidates = []
    for lesson in course.lessons:
        lp = state.get_lesson_progress(lesson.id)
        if lp.status != "completed":
            continue
        for i, question in enumerate(lesson.questions):
            sm2 = state.get_sm2(lesson.id, i, question.difficulty)
            if sm2.is_due:
                priority = 2.0 if lp.is_mistake(i) else 1.0
                candidates.append((lesson.id, i, question, priority))

    # ↓ This block was INSIDE the for-loop. Now it's outside.
    if not candidates:
        return []

    if len(candidates) <= max_questions:
        selected = [(lid, qi, q) for lid, qi, q, _ in candidates]
    else:
        weights = [c[3] for c in candidates]
        chosen = random.choices(candidates, weights=weights, k=max_questions)
        selected = [(lid, qi, q) for lid, qi, q, _ in chosen]

    random.shuffle(selected)  # ← was missing
    return selected
```

---

### Change 3.5 — Fix `process_answer` return type

**Replace the entire `process_answer` function with:**
```python
def process_answer(
    lesson: Lesson,
    question_idx: int,
    question: Question,
    was_correct: bool,
    confidence: Confidence,
    state: FullLearnerState,
    feedback_engine: FeedbackEngine,
) -> ProcessResult:
    fb = feedback_engine.generate(question, was_correct, confidence)

    sm2 = state.get_sm2(lesson.id, question_idx, question.difficulty)
    sm2.update(fb.quality)

    state.learner_model.update(question.difficulty, was_correct)

    xp = state.progress.award_xp(correct=was_correct)

    lp = state.get_lesson_progress(lesson.id)
    if was_correct:
        lp.record_correct(question_idx)
    else:
        lp.record_incorrect(question_idx)

    return ProcessResult(
        feedback=fb,
        xp_earned=xp,
        was_correct=was_correct,
        new_ability=state.learner_model.theta,
        next_review=sm2.next_review,
    )
```

---

### Change 3.6 — Fix `serve_course` (this has 8 bugs in one function)

**Replace the entire `serve_course` function with:**
```python
def serve_course(course: Course, state: FullLearnerState) -> FullLearnerState:
    feedback_engine = FeedbackEngine()
    session_info = state.progress.start_session()
    state.update_lesson_statuses(course)

    show_streak(session_info)

    while True:
        available = [
            (i, lesson) for i, lesson in enumerate(course.lessons)
            if state.get_lesson_progress(lesson.id).status == "available"
        ]
        completed = [
            (i, lesson) for i, lesson in enumerate(course.lessons)
            if state.get_lesson_progress(lesson.id).status == "completed"
        ]

        action = prompt_action(available, completed)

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
                user_answer = present_question(question)
                was_correct = check_answer(question, user_answer)
                confidence = ask_confidence()

                result = process_answer(
                    lesson, question_idx, question,
                    was_correct, confidence,
                    state, feedback_engine,
                )

                show_feedback(result.feedback)
                show_xp(result.xp_earned)

                if was_correct:
                    correct_count += 1
                else:
                    mistakes.append((question_idx, question))

            # BUG FIX: This entire block was INSIDE the for-loop above.
            #          It must be OUTSIDE — runs once after all questions.
            if mistakes:
                show_message("Let's revisit the ones you missed...")
                for mquestion_idx, mquestion in mistakes:
                    # BUG FIX: was using `question`/`question_idx` from outer loop
                    user_answer = present_question(mquestion)
                    was_correct = check_answer(mquestion, user_answer)

                    if was_correct:
                        sm2 = state.get_sm2(
                            lesson.id, mquestion_idx, mquestion.difficulty
                        )
                        sm2.update(3)
                        state.get_lesson_progress(lesson.id).record_correct(mquestion_idx)
                        correct_count += 1

                    show_feedback(
                        feedback_engine.generate(mquestion, was_correct, Confidence.UNSURE)
                    )

            # BUG FIX: This was INSIDE the mistakes loop.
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

                user_answer = present_question(question)           # FIX: was present_answer
                was_correct = check_answer(question, user_answer)  # FIX: was ask_confidence
                confidence = ask_confidence()                      # FIX: was missing

                result = process_answer(
                    lesson, question_idx, question,
                    was_correct, confidence,                       # FIX: confidence was undefined
                    state, feedback_engine,
                )
                show_feedback(result.feedback)
                show_xp(result.xp_earned)
                if was_correct:
                    correct_count += 1

            # BUG FIX: This was INSIDE the question loop.
            praise = feedback_engine.session_praise(correct_count, len(review_items))
            show_lesson_complete(praise, correct_count, len(review_items))

        # BUG FIX: was only inside the review branch
        state.update_lesson_statuses(course)

    # BUG FIX: `return state` was inside the while loop
    return state
```

---

## Summary

| File | # Changes | Effort |
|---|---|---|
| `quiz_creator.py` | 5 small targeted edits | 5 min |
| `learner_state.py` | Full rewrite (replace entire file) | Copy-paste |
| `quiz_handler.py` | 6 changes (3 targeted edits + 3 full function replacements) | 10 min |
