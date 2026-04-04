# Implementing the Duolingo Method in Your Quiz System

A practical guide mapping the five pillars of the Duolingo Method to your `QuizCreator` codebase, with working Python implementations for each.

---

## Your Current Architecture at a Glance

Your system does three things well: it renders PDF pages as images, uses a VLM to triage and generate diverse question types, and packages everything into a `Course → Lesson → Question` hierarchy. The data models are solid — you already have `difficulty` fields, `hint` fields, and a `got_correct` / `got_incorrect` split per lesson. What's missing is the **runtime learning loop**: how questions are *selected*, *sequenced*, *repeated*, and *adapted* over time. That's exactly where the Duolingo Method lives.

The table below maps each pillar to a concrete feature you can add:

| Duolingo Pillar | What It Means | Feature to Implement |
|---|---|---|
| Learn by Doing | Scaffolded, interactive exercises from day one | **Scaffolded question sequencing** — order by type difficulty within lessons |
| Personalized Learning | Adapt to individual learner performance | **Spaced repetition (SM-2)** + **adaptive difficulty selection** via Birdbrain-lite |
| Focus on What Matters | Teach what standards say matters | **Concept tagging** — tag questions to learning objectives for coverage tracking |
| Stay Motivated | Gamification, streaks, bite-sized sessions | **Streak tracker**, **XP system**, **session chunking** |
| Feel the Delight | Low anxiety, confidence building, humor | **Confidence-based feedback** + **receptive-first ordering** |

---

## 1. Spaced Repetition with SM-2

**Duolingo principle:** *"Spaced repetition means learners revisit new content frequently after they've first learned it, but later on they revisit that content less frequently, as long as they're consistently showing they know it."* (Section 2.2)

**Research:** Carpenter et al. (2022) showed spaced retrieval practice benefits long-term retention across domains. Lindsey et al. (2014) demonstrated that personalized spacing schedules outperform fixed ones — exactly what Duolingo's Birdbrain does at scale.

**What to add:** An SM-2-based scheduler that tracks per-question memory state and decides *when* each question should resurface.

### Data Model

```python
from dataclasses import dataclass, field
from datetime import datetime, timedelta


@dataclass
class SM2Stats:
    """Per-question spaced repetition state using the SM-2 algorithm."""
    easiness: float = 2.5        # EF (easiness factor), min 1.3
    interval_days: float = 1.0   # current interval in days
    repetitions: int = 0         # consecutive correct answers
    next_review: datetime = field(default_factory=datetime.now)

    def update(self, quality: int) -> None:
        """
        Update SM-2 state after a review.
        
        Args:
            quality: 0-5 score (0-1 = blackout/wrong, 2 = wrong but remembered 
                     after seeing answer, 3 = correct with difficulty, 
                     4 = correct, 5 = perfect/instant)
        """
        # Clamp quality
        quality = max(0, min(5, quality))

        # Update easiness factor
        self.easiness = max(
            1.3,
            self.easiness + 0.1 - (5 - quality) * (0.08 + (5 - quality) * 0.02)
        )

        if quality < 3:
            # Reset on failure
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

        self.next_review = datetime.now() + timedelta(days=self.interval_days)

    @property
    def is_due(self) -> bool:
        return datetime.now() >= self.next_review
```

### Integration with Your Models

Add a `review_state` dict to `Lesson` that maps question index → SM2Stats:

```python
from pydantic import BaseModel, Field
from typing import Dict


class Lesson(BaseModel):
    # ... your existing fields ...
    review_state: Dict[int, dict] = Field(default_factory=dict)
    # Keys are question indices, values are SM2Stats serialized as dicts

    def get_due_questions(self) -> list[int]:
        """Return indices of questions that are due for review."""
        now = datetime.now().isoformat()
        due = []
        for i in range(len(self.questions)):
            state = self.review_state.get(i)
            if state is None:
                due.append(i)  # never seen → due
            elif state.get("next_review", "") <= now:
                due.append(i)
            # else: not due yet, skip
        return due

    def record_answer(self, question_idx: int, quality: int) -> None:
        """Record an answer and update the spaced repetition schedule."""
        raw = self.review_state.get(question_idx)
        if raw:
            stats = SM2Stats(**raw)
        else:
            stats = SM2Stats()

        stats.update(quality)
        self.review_state[question_idx] = {
            "easiness": stats.easiness,
            "interval_days": stats.interval_days,
            "repetitions": stats.repetitions,
            "next_review": stats.next_review.isoformat(),
        }
```

### Quality Scoring by Question Type

Different question types map to SM-2 quality scores differently:

```python
def score_answer(question, user_correct: bool, time_seconds: float) -> int:
    """Convert a raw answer into an SM-2 quality score (0-5)."""
    if not user_correct:
        return 1  # wrong

    # Correct — now grade by speed and difficulty
    base_difficulty = getattr(question, "difficulty", 0.5)
    
    if time_seconds < 5:
        return 5   # instant recall
    elif time_seconds < 15:
        return 4   # comfortable
    elif time_seconds < 30:
        return 3   # correct but slow
    else:
        return 3   # correct with effort
```

---

## 2. Adaptive Difficulty (Birdbrain-Lite)

**Duolingo principle:** *"Targeting a learner's zone of proximal development, Duolingo provides them with content that is just difficult enough to be challenging, but not so challenging that they cannot achieve it with a little scaffolding."* (Section 2.2)

**Research:** Plass et al. (2015) on game-based learning foundations; Bjork & Bjork (2011) on "desirable difficulty" — harder-than-comfortable items improve long-term retention, but only when success rate stays above ~60%.

**What to add:** A lightweight learner model that estimates current ability and selects questions in the sweet spot.

```python
import random
from dataclasses import dataclass


@dataclass
class LearnerModel:
    """
    Tracks learner ability using a moving-window accuracy estimate.
    Inspired by Duolingo's Birdbrain but simplified to a single 
    ability parameter (theta) updated via exponential moving average.
    """
    theta: float = 0.3         # estimated ability [0, 1]
    alpha: float = 0.15        # learning rate for EMA update
    target_accuracy: float = 0.80  # Duolingo targets ~80% success
    history: list = None

    def __post_init__(self):
        self.history = self.history or []

    def update(self, question_difficulty: float, was_correct: bool) -> None:
        """Update ability estimate after each answer."""
        outcome = 1.0 if was_correct else 0.0
        self.theta = self.theta + self.alpha * (outcome - self.theta)
        self.theta = max(0.05, min(0.95, self.theta))
        self.history.append({
            "difficulty": question_difficulty,
            "correct": was_correct,
            "theta_after": self.theta,
        })

    @property
    def ideal_difficulty_range(self) -> tuple[float, float]:
        """
        Return the (min, max) difficulty range for the next question.
        Targets the zone of proximal development: questions where the 
        learner has ~70-85% chance of success.
        """
        center = self.theta
        return (max(0.0, center - 0.15), min(1.0, center + 0.15))

    def select_questions(
        self, available_questions: list, count: int = 5
    ) -> list:
        """
        Pick `count` questions from `available_questions` that best 
        match the learner's current ability level.
        """
        lo, hi = self.ideal_difficulty_range

        # Bucket into ideal, too-easy, too-hard
        ideal = [q for q in available_questions if lo <= q.difficulty <= hi]
        rest = [q for q in available_questions if q not in ideal]

        if len(ideal) >= count:
            return random.sample(ideal, count)

        # Fill with nearest-difficulty items from rest
        rest.sort(key=lambda q: abs(q.difficulty - self.theta))
        return ideal + rest[: count - len(ideal)]
```

### Combining with Spaced Repetition

In your session builder, merge both signals:

```python
def build_session(lesson: Lesson, learner: LearnerModel, max_questions: int = 10):
    """
    Build a learning session that balances spaced repetition 
    (what's due) with adaptive difficulty (what's appropriate).
    """
    due_indices = lesson.get_due_questions()
    due_questions = [lesson.questions[i] for i in due_indices]

    # Filter to appropriate difficulty
    selected = learner.select_questions(due_questions, count=max_questions)

    # Sort: easier first within the session (scaffolding)
    selected.sort(key=lambda q: getattr(q, "difficulty", 0.5))
    return selected
```

---

## 3. Scaffolded Question Sequencing (Learn by Doing)

**Duolingo principle:** *"Our interactive lessons are designed to draw attention to exactly what learners need to notice about a concept without the need to rely on explicit introductory overviews. Then, careful repetition of content with the right amount of variation enables learners to gradually pick up patterns."* (Section 2.1)

**Research:** The progression from receptive (recognition) to productive (recall) tasks is well-established in learning science. Duolingo starts every concept with tappable/receptive exercises before moving to production (Krashen, 1982; Ellis, 2005). Zosh et al. (2018) showed that active decision-making leads to better outcomes.

**What to add:** A type-difficulty ordering so each lesson flows from recognition → understanding → production.

```python
# Question types ordered from receptive (easy) to productive (hard)
QUESTION_TYPE_DIFFICULTY_ORDER = {
    "TrueFalseQuestion": 1,       # Recognition: evaluate a statement
    "MultipleChoiceQuestion": 2,   # Recognition: pick from options
    "MatchingQuestion": 3,         # Association: connect pairs
    "SortingQuestion": 4,          # Categorization: deeper understanding
    "FillInBlankQuestion": 5,      # Production: recall a word
    "OrderingQuestion": 6,         # Production: reconstruct sequence
    "FreeRecallQuestion": 7,       # Production: generate from memory
}


def scaffold_lesson_questions(questions: list) -> list:
    """
    Reorder questions within a lesson following Duolingo's 
    receptive-first → productive-later pattern.
    
    Within the same question type, easier difficulty comes first.
    """
    def sort_key(q):
        type_name = type(q).__name__
        type_order = QUESTION_TYPE_DIFFICULTY_ORDER.get(type_name, 99)
        difficulty = getattr(q, "difficulty", 0.5)
        return (type_order, difficulty)

    return sorted(questions, key=sort_key)
```

### Integrate into Course Creation

In your `create_course_for_pdf` method, add scaffolding right before saving:

```python
# In QuizCreator.create_course_for_pdf, after generating questions:
questions = scaffold_lesson_questions(questions)

# Also: if the learner gets one wrong, resurface it at end of lesson
# (Duolingo behavior from Section 2.2)
def resurface_mistakes(ordered_questions: list, mistakes: list) -> list:
    """Append missed questions to the end for a second attempt."""
    return ordered_questions + [q for q in mistakes if q not in ordered_questions]
```

---

## 4. Interleaved Review Sessions

**Duolingo principle:** *"At the end of each unit, a review skill presents previous mistakes along with other exercises from the unit so learners are practicing what they need to in a mixed, interleaved review setting, which is beneficial for later recall."* (Section 3.3, Math app)

**Research:** Foster et al. (2019) showed interleaving improves math learning through both discriminative contrast (telling things apart) and distributed practice. Carpenter et al. (2022) confirmed interleaved retrieval practice benefits transfer.

**What to add:** A review session generator that pulls due questions from *across* lessons, mixing topics.

```python
import random
from datetime import datetime


def build_review_session(
    course,
    learner: "LearnerModel",
    max_questions: int = 15,
    mistake_weight: float = 0.5,
) -> list[tuple[int, int]]:
    """
    Build a mixed review session pulling from all completed lessons.
    
    Returns list of (lesson_index, question_index) tuples.
    
    Interleaving topics from different lessons forces the learner 
    to discriminate between concepts — a key Duolingo technique.
    """
    candidates = []  # (lesson_idx, question_idx, priority)

    for li, lesson in enumerate(course.lessons):
        if lesson.status != "completed":
            continue

        for qi in lesson.get_due_questions():
            q = lesson.questions[qi]
            
            # Prioritize mistakes
            is_mistake = q in lesson.got_incorrect
            priority = mistake_weight if is_mistake else (1 - mistake_weight)
            
            # Boost items closer to being forgotten
            state = lesson.review_state.get(qi)
            if state:
                days_overdue = (
                    datetime.now() - datetime.fromisoformat(state["next_review"])
                ).days
                priority += max(0, days_overdue * 0.1)
            
            candidates.append((li, qi, priority))

    # Weighted random selection
    if len(candidates) <= max_questions:
        selected = [(li, qi) for li, qi, _ in candidates]
    else:
        weights = [c[2] for c in candidates]
        chosen = random.choices(candidates, weights=weights, k=max_questions)
        selected = [(li, qi) for li, qi, _ in chosen]

    # Shuffle to interleave topics (the key insight from Foster et al.)
    random.shuffle(selected)
    return selected
```

---

## 5. Streak and XP System (Stay Motivated)

**Duolingo principle:** *"We give learners a 'streak' to support learners in coming back each day... Research has shown that streaks are highly motivating and when people are made aware of how long their streak is, they have even more desire to keep it going."* (Section 2.4, citing Silverman & Barasch, 2022)

**Research:** Silverman & Barasch (2022) found that awareness of streak length increases motivation to continue. Landers et al. (2017) showed leaderboards outperform generic "do your best" goals. Alexiou & Schippers (2018) found unpredictable reward timing maximizes engagement.

**What to add:** A lightweight gamification layer.

```python
from dataclasses import dataclass, field
from datetime import datetime, date


@dataclass
class LearnerProgress:
    """Tracks streaks, XP, and session history."""
    current_streak: int = 0
    longest_streak: int = 0
    total_xp: int = 0
    last_session_date: date | None = None
    daily_goal: int = 20            # XP needed per day
    level: int = 1
    xp_for_next_level: int = 100

    # XP rewards calibrated to encourage "one more lesson" behavior
    XP_PER_CORRECT: int = 10
    XP_PER_PERFECT_LESSON: int = 25  # bonus for no mistakes
    XP_STREAK_BONUS: int = 5         # per streak day, up to 50

    def start_session(self) -> dict:
        """Call at session start. Returns streak info for UI."""
        today = date.today()

        if self.last_session_date is None:
            self.current_streak = 1
        elif (today - self.last_session_date).days == 1:
            self.current_streak += 1
        elif (today - self.last_session_date).days > 1:
            self.current_streak = 1
        # Same day: streak stays the same

        self.last_session_date = today
        self.longest_streak = max(self.longest_streak, self.current_streak)

        return {
            "streak": self.current_streak,
            "longest_streak": self.longest_streak,
            "level": self.level,
            "xp_today": 0,
            "daily_goal": self.daily_goal,
        }

    def award_xp(self, correct: bool, lesson_perfect: bool = False) -> int:
        """Award XP for an answer. Returns XP earned."""
        xp = 0
        if correct:
            xp += self.XP_PER_CORRECT
            # Streak bonus (capped at 50)
            xp += min(self.current_streak * self.XP_STREAK_BONUS, 50)

        if lesson_perfect:
            xp += self.XP_PER_PERFECT_LESSON

        self.total_xp += xp

        # Level up check
        while self.total_xp >= self.xp_for_next_level:
            self.total_xp -= self.xp_for_next_level
            self.level += 1
            self.xp_for_next_level = int(self.xp_for_next_level * 1.3)

        return xp
```

---

## 6. Bite-Sized Session Chunking

**Duolingo principle:** *"We split all the material into manageable chunks in order to decrease perceived effort, and make it easier for learners to stay motivated and do one more lesson. On average, a lesson takes no more than a few minutes."* (Section 2.4)

**Research:** Expectancy-value theory (Wigfield & Eccles, 2000) predicts learners are more likely to start a task they perceive as achievable. Splitting work into smaller units reduces perceived effort and increases completion rates.

**What to add:** Cap lesson size during generation, and offer short "speed round" review sessions.

```python
MAX_QUESTIONS_PER_LESSON = 8  # ~3-5 minutes at 20-40 sec per question
SPEED_ROUND_SIZE = 5


def chunk_lesson_questions(questions: list, max_per_lesson: int = MAX_QUESTIONS_PER_LESSON) -> list[list]:
    """
    Split a large question set into bite-sized lesson chunks.
    
    Each chunk maintains type diversity (not all true/false in one chunk).
    """
    if len(questions) <= max_per_lesson:
        return [questions]

    # Sort by type to distribute evenly
    from itertools import groupby
    by_type = {}
    for q in questions:
        t = type(q).__name__
        by_type.setdefault(t, []).append(q)

    # Round-robin across types to fill chunks
    chunks = []
    current_chunk = []
    type_queues = {t: list(qs) for t, qs in by_type.items()}

    while any(type_queues.values()):
        for t in list(type_queues.keys()):
            if type_queues[t]:
                current_chunk.append(type_queues[t].pop(0))
                if len(current_chunk) >= max_per_lesson:
                    chunks.append(current_chunk)
                    current_chunk = []
            else:
                del type_queues[t]

    if current_chunk:
        chunks.append(current_chunk)

    return chunks


def build_speed_round(course, learner: "LearnerModel") -> list:
    """
    Quick 5-question review session using only fast question types.
    Duolingo's Math app uses speed rounds for retrieval practice.
    """
    fast_types = {"TrueFalseQuestion", "MultipleChoiceQuestion", "FillInBlankQuestion"}

    pool = []
    for lesson in course.lessons:
        if lesson.status == "completed":
            for q in lesson.questions:
                if type(q).__name__ in fast_types:
                    pool.append(q)

    selected = learner.select_questions(pool, count=SPEED_ROUND_SIZE)
    return selected
```

---

## 7. Concept Tagging for Coverage Tracking (Focus on What Matters)

**Duolingo principle:** *"We use these standards to ensure that we're covering all that learners need to know and so that we take learners from beginner to more advanced levels in a sequence consistent with other educational experiences."* (Section 2.3)

**Research:** The CEFR and Common Core standards both organize learning into competency domains. Tracking coverage ensures no gaps and enables prerequisite checking.

**What to add:** A `concept` tag on each question (generated by the VLM), plus a coverage tracker.

### Updated Question Prompt

Add concept extraction to your question generation prompts:

```python
# Add to each question model:
class MultipleChoiceQuestion(BaseModel, frozen=True):
    concept_tag: str = Field(
        description="A short tag (2-5 words) identifying the core concept "
        "this question tests. E.g., 'spaced repetition', 'implicit learning', "
        "'phonemic awareness'. Used for tracking coverage across the course."
    )
    # ... rest of existing fields ...
```

### Coverage Tracker

```python
from collections import Counter


@dataclass
class CoverageTracker:
    """Track which concepts have been tested and mastered."""

    def analyze_coverage(self, course) -> dict:
        """Return a coverage report for all concepts in a course."""
        concept_counts = Counter()
        concept_mastery = {}  # concept → (correct, total)

        for lesson in course.lessons:
            for q in lesson.questions:
                tag = getattr(q, "concept_tag", "untagged")
                concept_counts[tag] += 1

                if tag not in concept_mastery:
                    concept_mastery[tag] = [0, 0]

                if q in lesson.got_correct:
                    concept_mastery[tag][0] += 1
                    concept_mastery[tag][1] += 1
                elif q in lesson.got_incorrect:
                    concept_mastery[tag][1] += 1

        return {
            "total_concepts": len(concept_counts),
            "coverage": {
                tag: {
                    "question_count": concept_counts[tag],
                    "attempted": concept_mastery.get(tag, [0, 0])[1],
                    "correct": concept_mastery.get(tag, [0, 0])[0],
                    "mastery_pct": (
                        round(100 * concept_mastery[tag][0] / concept_mastery[tag][1])
                        if concept_mastery.get(tag, [0, 0])[1] > 0
                        else 0
                    ),
                }
                for tag in sorted(concept_counts)
            },
            "weak_concepts": [
                tag
                for tag, (correct, total) in concept_mastery.items()
                if total > 0 and correct / total < 0.6
            ],
        }
```

---

## 8. Confidence-Based Feedback (Feel the Delight)

**Duolingo principle:** *"Researchers have found that when learners received feedback on their answers for which they had low confidence, they were more likely to retain correct ideas."* (Section 2.5, citing Butler et al., 2008)

**Research:** Butler et al. (2008) showed that corrective feedback is most effective for low-confidence correct responses — the "I guessed right but didn't know why" moment. Dweck (2007) showed effort-based praise increases perseverance. Ramirez et al. (2018) found streamlined exercises with minimal words decrease math anxiety.

**What to add:** Ask for confidence before revealing the answer, then adapt the feedback message.

```python
from enum import Enum


class Confidence(str, Enum):
    GUESSING = "guessing"
    UNSURE = "unsure"
    CONFIDENT = "confident"
    CERTAIN = "certain"


@dataclass
class FeedbackEngine:
    """
    Generate Duolingo-style feedback that adapts to both correctness 
    and confidence level. Based on Butler et al. (2008).
    """

    def generate_feedback(
        self,
        question,
        was_correct: bool,
        confidence: Confidence,
    ) -> dict:
        """Return a feedback dict with message, explanation level, and SM-2 quality."""
        
        explanation = getattr(question, "explanation", "")
        hint = getattr(question, "hint", "")

        if was_correct and confidence == Confidence.CERTAIN:
            # High confidence, correct → brief praise, move on
            return {
                "message": "Correct! Nice work.",
                "show_explanation": False,
                "sm2_quality": 5,
                "emoji": "star",
            }

        elif was_correct and confidence in (Confidence.GUESSING, Confidence.UNSURE):
            # Low confidence but correct → this is where learning happens!
            # Butler et al. (2008): feedback here maximizes retention
            return {
                "message": "Correct! Here's why — so it sticks.",
                "show_explanation": True,
                "explanation": explanation,
                "sm2_quality": 3,  # lower score → review sooner
                "emoji": "lightbulb",
            }

        elif was_correct and confidence == Confidence.CONFIDENT:
            return {
                "message": "Correct!",
                "show_explanation": False,
                "sm2_quality": 4,
                "emoji": "check",
            }

        elif not was_correct and confidence == Confidence.CERTAIN:
            # Confident but wrong → address the misconception gently
            return {
                "message": "Not quite — this is a common mix-up.",
                "show_explanation": True,
                "explanation": explanation,
                "hint_for_retry": hint,
                "sm2_quality": 1,
                "emoji": "thinking",
            }

        else:
            # Wrong and knew it was shaky → encouraging, show hint
            return {
                "message": "No worries — here's a hint for next time.",
                "show_explanation": True,
                "explanation": explanation,
                "hint_for_retry": hint,
                "sm2_quality": 1,
                "emoji": "muscle",
            }


    def effort_praise(self, session_stats: dict) -> str:
        """
        Effort-based praise (Dweck, 2007) — praise the work, not the talent.
        Duolingo uses this at lesson end.
        """
        accuracy = session_stats.get("accuracy", 0)
        total = session_stats.get("total_answered", 0)

        if accuracy >= 1.0:
            return "Perfect session! Your practice is paying off."
        elif accuracy >= 0.8:
            return f"Great effort — {total} questions tackled and you nailed most of them."
        elif accuracy >= 0.6:
            return "You're building solid foundations. Keep at it!"
        else:
            return "Every attempt makes your brain stronger. You've got this."
```

---

## 9. Lesson Unlocking and Progress Path

**Duolingo principle:** *"Each time the learner completes a lesson, the next one on the path unlocks, creating an 'intrinsic loop' that motivates learners to keep learning."* (Section 3.2)

**Research:** Miklasz (2021) and Yee (2013) on gamification principles — visible progress on a linear path combined with unlocking creates an intrinsic motivation loop.

**What to add:** Use your existing `LessonStatus` enum to manage a linear unlock path.

```python
def update_lesson_statuses(course) -> None:
    """
    Unlock lessons linearly. First lesson is always available.
    Subsequent lessons unlock when the previous one is completed.
    
    Completion requires answering all questions at least once 
    with >= 70% accuracy.
    """
    COMPLETION_THRESHOLD = 0.70

    for i, lesson in enumerate(course.lessons):
        if i == 0:
            if lesson.status == "locked":
                lesson.status = "available"
            continue

        prev = course.lessons[i - 1]
        if prev.status == "completed" and lesson.status == "locked":
            lesson.status = "available"

    # Check if any "available" lessons should be marked "completed"
    for lesson in course.lessons:
        if lesson.status != "available":
            continue

        total = len(lesson.questions)
        attempted = len(lesson.got_correct) + len(lesson.got_incorrect)
        if attempted < total:
            continue

        accuracy = len(lesson.got_correct) / total if total > 0 else 0
        if accuracy >= COMPLETION_THRESHOLD:
            lesson.status = "completed"
```

---

## 10. Putting It All Together — The Session Runner

Here's how all the pieces connect in a single session loop:

```python
from dataclasses import dataclass


@dataclass
class SessionRunner:
    """Orchestrates a complete Duolingo-style learning session."""
    course: object           # your Course model
    learner: LearnerModel
    progress: LearnerProgress
    feedback: FeedbackEngine

    def run_lesson(self, lesson_idx: int) -> dict:
        lesson = self.course.lessons[lesson_idx]
        session_info = self.progress.start_session()

        # 1. Build session with adaptive difficulty + spaced repetition
        questions = build_session(lesson, self.learner, max_questions=8)

        # 2. Scaffold: receptive first, productive last
        questions = scaffold_lesson_questions(questions)

        results = []
        mistakes = []

        for q in questions:
            # 3. Present question, collect answer + confidence
            # (In a real app, this is async UI; here it's the data flow)
            was_correct = yield q  # placeholder for actual UI interaction
            confidence = yield "ask_confidence"
            
            # 4. Generate adaptive feedback
            fb = self.feedback.generate_feedback(q, was_correct, confidence)
            
            # 5. Update all systems
            qi = lesson.questions.index(q)
            lesson.record_answer(qi, fb["sm2_quality"])
            self.learner.update(q.difficulty, was_correct)
            xp = self.progress.award_xp(was_correct)

            if was_correct:
                if q not in lesson.got_correct:
                    lesson.got_correct.append(q)
            else:
                mistakes.append(q)
                if q not in lesson.got_incorrect:
                    lesson.got_incorrect.append(q)

            results.append({"question": q, "correct": was_correct, "xp": xp, "feedback": fb})

        # 6. Resurface mistakes at end (Duolingo's key pattern)
        if mistakes:
            for q in mistakes:
                was_correct = yield q  # second attempt
                if was_correct:
                    qi = lesson.questions.index(q)
                    lesson.record_answer(qi, 3)  # correct with difficulty

        # 7. Update lesson statuses
        update_lesson_statuses(self.course)

        # 8. End-of-session praise (effort-based)
        total = len(results)
        correct_count = sum(1 for r in results if r["correct"])
        praise = self.feedback.effort_praise({
            "accuracy": correct_count / total if total else 0,
            "total_answered": total,
        })

        return {
            "results": results,
            "streak": session_info["streak"],
            "praise": praise,
            "xp_earned": sum(r["xp"] for r in results),
            "level": self.progress.level,
        }
```

---

## Implementation Priority

If you're implementing incrementally, this is the order that gives the most impact for the least effort:

| Priority | Feature | Effort | Impact | Why First |
|---|---|---|---|---|
| 1 | Scaffolded question ordering | ~30 min | High | Zero infrastructure needed — just sort your existing questions |
| 2 | Bite-sized chunking | ~30 min | High | Cap at 8 questions/lesson during `create_course_for_pdf` |
| 3 | SM-2 spaced repetition | ~2 hrs | Very High | The single highest-ROI feature for retention (Carpenter et al., 2022) |
| 4 | Lesson unlocking | ~1 hr | Medium | Your `LessonStatus` enum is already there, just wire it up |
| 5 | Adaptive difficulty | ~2 hrs | High | Combine with SM-2 for the full "Birdbrain-lite" experience |
| 6 | Streak + XP | ~1 hr | Medium | Pure motivation — no learning model changes needed |
| 7 | Interleaved review | ~2 hrs | High | Requires SM-2 to be in place first |
| 8 | Confidence-based feedback | ~1 hr | Medium | Needs a UI to ask confidence; backend is simple |
| 9 | Concept tagging | ~2 hrs | Medium | Requires updating VLM prompts and re-generating courses |
| 10 | Coverage tracking | ~1 hr | Low | Nice-to-have analytics; needs concept tags first |

---

## References

All research citations referenced in this guide are from the Duolingo Method whitepaper (Freeman et al., 2023) and include: Bjork & Bjork (2011) on desirable difficulty, Butler et al. (2008) on confidence-feedback interactions, Carpenter et al. (2022) on spaced retrieval practice, Dweck (2007) on effort-based praise, Foster et al. (2019) on interleaved practice, Lindsey et al. (2014) on personalized spacing, Plass et al. (2015) on game-based learning, Silverman & Barasch (2022) on streaks, Wigfield & Eccles (2000) on expectancy-value theory, and Zosh et al. (2018) on active learning.
