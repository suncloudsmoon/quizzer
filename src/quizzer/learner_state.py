from __future__ import annotations

import random
from datetime import datetime, timedelta, date
from enum import Enum
from pathlib import Path
from textwrap import dedent
from typing import ClassVar
from llama_index.core import Settings
from pydantic import BaseModel, Field

from quizzer.quiz_creator import Question, Course


class SM2Stats(BaseModel):
    """
    Per-question spaced repetition state.

    `easiness` starts seeded from tthe question's static `difficulty`,
    then drifts based on actual performance. This is how difficulty
    (property of the question) integrates with easiness (property of
    the learner's relationship with the question).
    """

    easiness: float = 2.5
    interval_days: float = 1.0
    repetitions: int = 0
    next_review: str = "" # in ISO

    @classmethod
    def from_question_difficulty(cls, difficulty: float) -> SM2Stats:
        """
        Seeds the initial easiness from the question's static difficulty.

        difficulty 0.0 (easy) -> easiness 2.5
        difficulty 0.5 (medium) -> easiness 1.9
        difficulty 1.0 (hard) -> easiness 1.3
        """
        
        initial_ef = 2.5 - (difficulty * 1.2)
        return cls(
            easiness=initial_ef,
            next_review=datetime.now().isoformat()
        )

    def update(self, quality: int):
        """
        Update after a review. quality is 0-5:
            0-1 = wrong
            2   = wrong, but recognized answer when shown
            3   = correct with significant difficulty
            4   = correct after brief hesitation
            5   = instant, perfect recall
        """

        quality = max(0, min(5, quality))
        self.easiness = max(
            1.3,
            self.easiness + 0.1 - (5 - quality) * (0.08 + (5 - quality) * 0.02)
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


class LearningHistory(BaseModel):
    difficulty: float
    correct: bool
    theta_after: float


class LearnerModel(BaseModel):
    """
    Estimates the learner's current ability level using an exponential
    moving average of their performance. Used to select questions in
    the zone of proximal development.
    """

    theta: float = 0.3
    alpha: float = 0.15
    history: list[LearningHistory] = Field(default_factory=list)

    def update(self, question_difficulty: float, was_correct: bool):
        outcome = 1.0 if was_correct else 0.0
        self.theta = self.theta + self.alpha * (outcome - self.theta)
        self.theta = max(0.05, min(0.95, self.theta))
        self.history.append(LearningHistory(
            difficulty=question_difficulty,
            correct=was_correct,
            theta_after=self.theta
        ))
    
    @property
    def ideal_difficulty_range(self) -> tuple[float, float]:
        """Range where the learner has ~70-85% chance of success."""
        return (max(0.0, self.theta - 0.15), min(1.0, self.theta + 0.15))
    
    def select_questions(self, candidates: list, count: int = 8) -> list:
        """Pick questions closest to the learner's zone of proximal development."""

        lo, hi = self.ideal_difficulty_range

        ideal = [question for question in candidates if lo <= question.difficulty <= hi]
        rest = [question for question in candidates if question not in ideal]
        rest.sort(key=lambda q: abs(q.difficulty - self.theta))

        pool = ideal + rest
        return pool[:count]


class LearnerProgress(BaseModel):
    """Tracks streaks, XP, and leveling. Pure gamification layer."""

    current_streak: int = 0
    longest_streak: int = 0
    total_xp: int = 0
    last_session_date: str | None = None
    level: int = 1
    xp_for_next_level: int = 100

    XP_CORRECT: ClassVar[int] = 10
    XP_PERFECT_LESSON: ClassVar[int] = 25
    XP_STREAK_BONUS_PER_DAY: ClassVar[int] = 5
    XP_STREAK_BONUS_CAP: ClassVar[int] = 50

    def start_session(self):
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
            
        self.last_session_date = today
        self.longest_streak = max(self.longest_streak, self.current_streak)

    def award_xp(self, correct: bool, lesson_perfect: bool = False) -> int:
        """Award XP for a single answer. Returns XP earned this call."""
        xp = 0
        if correct:
            xp += self.XP_CORRECT
            xp += min(
                self.current_streak * self.XP_STREAK_BONUS_PER_DAY,
                self.XP_STREAK_BONUS_CAP
            )
        if lesson_perfect:
            xp += self.XP_PERFECT_LESSON
        
        self.total_xp += xp

        # Level up
        while self.total_xp >= self.xp_for_next_level:
            self.total_xp -= self.xp_for_next_level
            self.level += 1
            self.xp_for_next_level = int(self.xp_for_next_level * 1.3)

        return xp
    

class Confidence(str, Enum):
    GUESSING = "guessing"
    UNSURE = "unsure"
    CONFIDENT = "confident"
    CERTAIN = "certain"

class Feedback(BaseModel):
    """Returned by FeedbackEngine.generate()."""
    message: str
    show_explanation: bool
    explanation: str = ""
    hint: str = ""
    quality: int

QUALITY_MAP: dict[tuple[bool, Confidence], int] = {
    (True, Confidence.CERTAIN): 5,
    (True, Confidence.CONFIDENT): 4,
    (True, Confidence.UNSURE): 3,
    (True, Confidence.GUESSING): 3,
    (False, Confidence.CERTAIN): 1,
    (False, Confidence.CONFIDENT): 1,
    (False, Confidence.UNSURE): 2,
    (False, Confidence.GUESSING): 0
}

TEMPLATES = {
    (True, "low"): ("Correct - here's why, so it sticks next time.", True),
    (True, "high"): ("Correct!", False),
    (False, "certain"): ("Not quite - this is a common mix-up.", True),
    (False, "mid"): ("Not this time, but you were on the right track.", True),
    (False, "low"): ("No worries - this one's tricky. Here's how it works.", True)
}

def _bucket(confidence: Confidence, correct: bool) -> str:
    if correct:
        return "low" if confidence in (Confidence.GUESSING, Confidence.UNSURE) else "high"
    if confidence == Confidence.CERTAIN:
        return "certain"
    if confidence in (Confidence.UNSURE, Confidence.CONFIDENT):
        return "mid"
    return "low"

class SessionPraise(BaseModel):
    sentence: str = Field(description="A single sentence of effort-based encouragement.")


class FeedbackEngine(BaseModel):
    """
    Generates feedback adapted to correctness x confidence.

    Key insight from Butler et al. (2008): feedback on LOW-CONFIDENCE
    CORRECT answers produces the biggest retention gains.
    """

    def score_quality(self, correct: bool, confidence: Confidence) -> int:
        return QUALITY_MAP.get((correct, confidence), 1)
    
    def generate(self, question, correct: bool, confidence: Confidence) -> Feedback:
        quality = self.score_quality(correct, confidence)
        b = _bucket(confidence, correct)
        message, show_explanation = TEMPLATES[(correct, b)]

        return Feedback(
            message=message,
            show_explanation=show_explanation,
            explanation=getattr(question, "explanation", ""),
            hint=getattr(question, "hint", ""),
            quality=quality,
        )

    def _fallback_session_praise(self, correct_count: int, total: int) -> str:
        if total == 0:
            return "Every attempt strengthens your understanding. You've got this."

        ratio = correct_count / total
        if ratio >= 0.9:
            return "You stayed focused, learned from each prompt, and finished this session strong."
        if ratio >= 0.7:
            return "You kept steady momentum through this session, and that kind of practice really adds up."
        if ratio >= 0.4:
            return "You kept showing up for the hard parts, and that effort is exactly how understanding grows."
        return "You stuck with challenging material today, and every honest attempt is building the foundation."

    def session_praise(self, correct_count: int, total: int) -> str:
        if total == 0:
            return "Every attempt strengthens your understanding. You've got this."

        ratio = correct_count / total

        prompt = dedent(f"""\
            A learner just finished a study session.
            They got {correct_count} out of {total} questions correct ({ratio:.0%}).
            Write a single sentence of effort-based encouragement
            (praise the work, not the talent). Be warm and specific 
            to their score. Just the sentence, nothing else.""")
        try:
            sentence = Settings.llm.as_structured_llm(SessionPraise).complete(prompt).raw.sentence
            if sentence:
                return sentence
        except Exception:
            pass
        return self._fallback_session_praise(correct_count, total)


class LessonProgress(BaseModel):
    """
    Per-lesson learner tracking. All of this used to live on the Course
    object (Lesson.got_correct, Lesson.got_incorrect, Lesson.status).
    """

    correct_indices: set[int] = Field(default_factory=set)
    incorrect_indices: set[int] = Field(default_factory=set)
    status: str = "locked" # can be "available", "completed" as well

    def record_correct(self, question_idx: int):
        self.correct_indices.add(question_idx)
    
    def record_incorrect(self, question_idx: int):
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


class ProcessResult(BaseModel):
    feedback: Feedback
    xp_earned: int
    was_correct: bool
    new_ability: float
    next_review: str


class FullLearnerState(BaseModel):
    """
    All per-learner runtime state
    """

    learner_model: LearnerModel = Field(default_factory=LearnerModel)
    progress: LearnerProgress = Field(default_factory=LearnerProgress)
    review_states: dict[str, dict[int, SM2Stats]] = Field(default_factory=dict)
    lesson_progress: dict[str, LessonProgress] = Field(default_factory=dict)


    def get_sm2(self, lesson_id: str, question_idx: int, difficulty: float) -> SM2Stats:
        """Get or create SM2Stats for a specific question."""
        
        lesson_reviews = self.review_states.setdefault(lesson_id, {})
        existing = lesson_reviews.get(question_idx)
        if existing:
            return existing
        new = SM2Stats.from_question_difficulty(difficulty)
        lesson_reviews[question_idx] = new
        return new
    
    def save_sm2(self, lesson_id: str, question_idx: int, stats: SM2Stats):
        self.review_states.setdefault(lesson_id, {})[question_idx] = stats

    def get_lesson_progress(self, lesson_id: str) -> LessonProgress:
        """Get or create LessonProgress for a lesson."""
        if lesson_id not in self.lesson_progress:
            self.lesson_progress[lesson_id] = LessonProgress()
        return self.lesson_progress[lesson_id]
    
    def update_lesson_statuses(self, course: Course):
        """
        Linear unlock: first lesson always available. Each subsequent
        lesson unlocks when the previous one is completed (>= 70 accuracy,
        all questions attempted).
        """

        for i, lesson in enumerate(course.lessons):
            lp = self.get_lesson_progress(lesson.id)

            if i == 0 and lp.status == "locked":
                lp.status = "available"
            
            if lp.status == "available":
                total = len(lesson.questions)
                if lp.total_attempted >= total and total > 0:
                    if lp.accuracy >= 0.70:
                        lp.status = "completed"
            
            if i > 0:
                prev_lp = self.get_lesson_progress(course.lessons[i-1].id)
                if prev_lp.status == "completed" and lp.status == "locked":
                    lp.status = "available"
    
    def save(self, path: Path):
        path.write_text(self.model_dump_json(indent=2), encoding="utf-8")
    
    @classmethod
    def load(cls, path: Path) -> FullLearnerState:
        if not path.exists():
            return cls()
        return cls.model_validate_json(path.read_text(encoding="utf-8"))
