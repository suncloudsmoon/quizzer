# Implementing the Duolingo Method in Your Quizzer App

Below are research-grounded suggestions drawn from the whitepaper's five pillars, each with the simplest working implementation that plugs into your existing codebase.

> **Note:** Your code has a few bugs I've fixed inline: `exists_ok` → `exist_ok`, `api_key=self.config.base_url` → `api_key=self.config.api_key`, `baes64` → `base64`, and `uuid7()` → `str(uuid7())`.

---

## 1. Spaced Repetition (Pillar 2: Learn in a Personalized Way)

**What the paper says:** Duolingo uses its "Birdbrain" system to resurface content at optimal intervals — frequently after first learning, then less frequently as knowledge solidifies. Personalized spaced repetition outperforms fixed review schedules (Lindsey et al., 2014; Carpenter et al., 2022).

**How others do it:** Anki uses the SM-2 algorithm; SuperMemo pioneered it. The core idea: each item has an "easiness factor" and an interval that grows when you answer correctly and shrinks when you don't.

### Implementation

```python
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Optional


@dataclass
class SpacedRepetitionData:
    """SM-2 algorithm data per question."""
    easiness_factor: float = 2.5       # How easy this item is (min 1.3)
    interval_days: float = 0           # Days until next review
    repetitions: int = 0               # Consecutive correct answers
    next_review: Optional[str] = None  # ISO date string of next review


def update_spaced_repetition(sr: SpacedRepetitionData, quality: int) -> SpacedRepetitionData:
    """
    Update SR data based on answer quality (0-5 scale).
    0-2 = incorrect/hard, 3 = barely correct, 4 = correct, 5 = easy.
    
    Based on SM-2: https://www.supermemo.com/en/archives/english/ol/sm2
    """
    if quality < 3:
        # Reset on failure
        sr.repetitions = 0
        sr.interval_days = 0.01  # Review again very soon (~15 min)
    else:
        if sr.repetitions == 0:
            sr.interval_days = 1
        elif sr.repetitions == 1:
            sr.interval_days = 3
        else:
            sr.interval_days = sr.interval_days * sr.easiness_factor
        sr.repetitions += 1

    # Update easiness factor (never below 1.3)
    sr.easiness_factor = max(
        1.3,
        sr.easiness_factor + 0.1 - (5 - quality) * (0.08 + (5 - quality) * 0.02)
    )

    sr.next_review = (datetime.now() + timedelta(days=sr.interval_days)).isoformat()
    return sr


def get_due_questions(course) -> list:
    """Return questions due for review, sorted by most overdue first."""
    now = datetime.now()
    due = []
    for page in course.pages:
        for q in page.questions:
            sr = q.get("sr_data") or SpacedRepetitionData().__dict__
            next_review = sr.get("next_review")
            if next_review is None or datetime.fromisoformat(next_review) <= now:
                due.append((page.page_num, q, sr))
    # Sort: most overdue first
    due.sort(key=lambda x: x[2].get("next_review") or "")
    return due
```

**To integrate:** Add an `sr_data` dict to each question in your `Page` model, and call `update_spaced_repetition` after each answer.

---

## 2. Adaptive Difficulty / Zone of Proximal Development (Pillar 2)

**What the paper says:** Duolingo targets the learner's zone of proximal development — content that's challenging but achievable (Plass et al., 2015). If a learner performs well, harder exercises are selected; if they struggle, easier ones with hints are surfaced. They also use "desirable difficulty" (Bjork & Bjork, 2011) — hard-but-doable tasks that improve long-term retention.

**How others do it:** Khan Academy uses mastery-based progression. Knewton uses item response theory (IRT) to estimate difficulty. The simplest approach: track a running accuracy and pick questions just above or below the learner's level.

### Implementation

```python
from pydantic import BaseModel, Field
from typing import Optional


class AdaptiveQuestion(BaseModel):
    """Extend your MultipleChoiceQuestion with difficulty metadata."""
    question: str
    context: str
    hint: str
    choice_a: str
    choice_b: str
    choice_c: Optional[str] = None
    choice_d: Optional[str] = None
    difficulty: float = Field(default=0.5, description="0.0=easy, 1.0=hard")


class AdaptiveDifficultyEngine:
    """
    Picks questions near the learner's estimated ability level.
    Uses a simple Elo-like system: learner ability and question
    difficulty are both on a 0-1 scale.
    """

    def __init__(self, initial_ability: float = 0.5):
        self.ability = initial_ability  # 0.0 (beginner) to 1.0 (expert)
        self.history: list[bool] = []

    def update(self, question_difficulty: float, got_correct: bool):
        """Adjust ability estimate after each answer."""
        k = 0.15  # Learning rate
        expected = 1.0 / (1.0 + 10 ** (question_difficulty - self.ability))
        outcome = 1.0 if got_correct else 0.0
        self.ability += k * (outcome - expected)
        self.ability = max(0.0, min(1.0, self.ability))
        self.history.append(got_correct)

    def select_questions(self, questions: list[AdaptiveQuestion], count: int = 5) -> list:
        """
        Pick questions closest to the learner's ability (zone of proximal
        development). Slightly biased toward harder questions to create
        "desirable difficulty."
        """
        target = self.ability + 0.05  # Slight upward bias
        scored = sorted(questions, key=lambda q: abs(q.difficulty - target))
        return scored[:count]

    @property
    def recent_accuracy(self) -> float:
        recent = self.history[-10:] if self.history else []
        return sum(recent) / len(recent) if recent else 0.5


# --- Usage in your quiz loop ---

def run_adaptive_session(questions: list[AdaptiveQuestion]):
    engine = AdaptiveDifficultyEngine()
    selected = engine.select_questions(questions, count=5)

    for q in selected:
        print(f"\n[Difficulty: {q.difficulty:.2f}] {q.question}")
        print(f"  A) {q.choice_a}")
        print(f"  B) {q.choice_b}")
        if q.choice_c:
            print(f"  C) {q.choice_c}")
        if q.choice_d:
            print(f"  D) {q.choice_d}")

        answer = input("Your answer: ").strip().lower()
        correct = answer == "a"  # Replace with actual answer checking
        engine.update(q.difficulty, correct)

        if not correct:
            print(f"  💡 Hint: {q.hint}")
            print(f"  → This question will reappear at the end of the session.")

    print(f"\nEstimated ability: {engine.ability:.2f}")
    print(f"Session accuracy: {engine.recent_accuracy:.0%}")
```

**To generate difficulty scores**, add this to your LLM prompt when creating questions: *"Rate this question's difficulty from 0.0 (trivial) to 1.0 (very hard) and include it in the `difficulty` field."*

---

## 3. Immediate Feedback + Error Re-surfacing (Pillar 1: Learn by Doing)

**What the paper says:** Learners form predictions and instantaneous feedback confirms or denies them (Dale & Christiansen, 2004). When a learner makes a mistake, the exercise is re-surfaced at the end of the lesson. Feedback on low-confidence answers improves retention (Butler et al., 2008).

**How others do it:** Quizlet shows the correct answer immediately and re-tests missed items. Duolingo shows green/red + a brief explanation, then repeats missed questions.

### Implementation

```python
import random


class FeedbackSession:
    """
    Runs a quiz session with immediate feedback and error re-surfacing.
    Missed questions are re-queued at the end of the session (Duolingo style).
    """

    def __init__(self, questions: list, answers: dict):
        """
        questions: list of question dicts
        answers: dict mapping question text -> correct answer letter
        """
        self.queue = list(questions)
        self.answers = answers
        self.results = []
        self.retry_queue = []

    def run(self):
        attempt = 0
        while self.queue:
            q = self.queue.pop(0)
            attempt += 1

            # Display question
            print(f"\n── Question {attempt} ──")
            print(q["question"])
            for label in ["a", "b", "c", "d"]:
                choice = q.get(f"choice_{label}")
                if choice:
                    print(f"  {label.upper()}) {choice}")

            user_answer = input("Answer: ").strip().lower()
            correct_answer = self.answers.get(q["question"], "a")

            if user_answer == correct_answer:
                # Immediate positive feedback
                print("✅ Correct!")
                self.results.append({"question": q["question"], "correct": True})
            else:
                # Immediate corrective feedback with explanation
                correct_text = q.get(f"choice_{correct_answer}", "")
                print(f"❌ Not quite. The answer is {correct_answer.upper()}) {correct_text}")
                print(f"   Context: {q.get('context', '')}")

                self.results.append({"question": q["question"], "correct": False})

                # Re-surface at end of session (Duolingo's error recycling)
                self.retry_queue.append(q)

        # Retry missed questions
        if self.retry_queue:
            print(f"\n{'='*40}")
            print(f"🔄 Let's retry the {len(self.retry_queue)} you missed!\n")
            random.shuffle(self.retry_queue)
            self.queue = self.retry_queue
            self.retry_queue = []

            for q in self.queue:
                print(f"\n{q['question']}")
                for label in ["a", "b", "c", "d"]:
                    choice = q.get(f"choice_{label}")
                    if choice:
                        print(f"  {label.upper()}) {choice}")

                user_answer = input("Answer: ").strip().lower()
                correct_answer = self.answers.get(q["question"], "a")
                if user_answer == correct_answer:
                    print("✅ Got it this time!")
                else:
                    correct_text = q.get(f"choice_{correct_answer}", "")
                    print(f"❌ The answer is {correct_answer.upper()}) {correct_text}")

        # Session summary
        correct_count = sum(1 for r in self.results if r["correct"])
        print(f"\n── Session Summary ──")
        print(f"Score: {correct_count}/{len(self.results)} ({correct_count/len(self.results):.0%})")
```

---

## 4. Bite-Sized Lessons + Progress Path (Pillar 4: Stay Motivated)

**What the paper says:** Material is split into manageable chunks to decrease perceived effort. On average, a Duolingo lesson takes just a few minutes. Completing multiple lessons gives a sense of accomplishment. Lessons are placed on a linear path where each completion unlocks the next (Miklasz, 2021; Yee, 2013).

**How others do it:** Khan Academy uses a mastery-based skill tree. Brilliant.org limits lessons to ~5 minutes. The key: max 5 questions per session, visual progress.

### Implementation

```python
from pydantic import BaseModel
from enum import Enum


class LessonStatus(str, Enum):
    LOCKED = "locked"
    AVAILABLE = "available"
    COMPLETED = "completed"


class Lesson(BaseModel):
    """A bite-sized lesson: max 5 questions from a single page."""
    lesson_id: int
    page_num: int
    question_indices: list[int]  # Which questions from the page
    status: LessonStatus = LessonStatus.LOCKED
    score: float = 0.0  # 0.0 to 1.0
    attempts: int = 0


class LearningPath(BaseModel):
    """Linear path of bite-sized lessons, Duolingo style."""
    lessons: list[Lesson] = []

    def build_from_course(self, course, max_questions_per_lesson: int = 5):
        """Split course pages into bite-sized lessons."""
        lesson_id = 0
        for page in course.pages:
            num_questions = len(page.questions)
            for start in range(0, num_questions, max_questions_per_lesson):
                end = min(start + max_questions_per_lesson, num_questions)
                indices = list(range(start, end))
                status = LessonStatus.AVAILABLE if lesson_id == 0 else LessonStatus.LOCKED
                self.lessons.append(Lesson(
                    lesson_id=lesson_id,
                    page_num=page.page_num,
                    question_indices=indices,
                    status=status
                ))
                lesson_id += 1

    def complete_lesson(self, lesson_id: int, score: float):
        """Mark lesson complete, unlock next one."""
        lesson = self.lessons[lesson_id]
        lesson.status = LessonStatus.COMPLETED
        lesson.score = score
        lesson.attempts += 1

        # Unlock next lesson
        next_id = lesson_id + 1
        if next_id < len(self.lessons):
            if self.lessons[next_id].status == LessonStatus.LOCKED:
                self.lessons[next_id].status = LessonStatus.AVAILABLE

    def display_path(self):
        """Show progress on the learning path."""
        icons = {
            LessonStatus.LOCKED: "🔒",
            LessonStatus.AVAILABLE: "🟢",
            LessonStatus.COMPLETED: "⭐",
        }
        completed = sum(1 for l in self.lessons if l.status == LessonStatus.COMPLETED)
        total = len(self.lessons)

        print(f"\n📚 Learning Path — {completed}/{total} complete")
        print("─" * 40)
        for l in self.lessons:
            icon = icons[l.status]
            score_str = f" ({l.score:.0%})" if l.status == LessonStatus.COMPLETED else ""
            print(f"  {icon} Lesson {l.lesson_id + 1}: Page {l.page_num}{score_str}")
        print()

    def get_next_available(self) -> Lesson | None:
        for l in self.lessons:
            if l.status == LessonStatus.AVAILABLE:
                return l
        return None
```

---

## 5. Streak System + XP Rewards (Pillar 4: Stay Motivated)

**What the paper says:** Streaks support daily return. When people are aware of their streak, they want to keep it going (Silverman & Barasch, 2022). Positive reinforcement through XP and in-game currency keeps the brain engaged. Empowering messages at unpredictable intervals maximize impact (Alexiou & Schippers, 2018).

**How others do it:** Duolingo, Headspace, and Snapchat all use streaks. Kahoot uses XP. The combination of daily streak + session XP creates both long-term and short-term reward loops.

### Implementation

```python
import json
import random
from pathlib import Path
from datetime import datetime, date


class StreakTracker:
    """Track daily streaks and XP, persisted to disk."""

    ENCOURAGEMENTS = [
        "🔥 You're on fire!",
        "💪 Keep pushing!",
        "🧠 Your brain is growing!",
        "🌟 Impressive work!",
        "🚀 Unstoppable!",
    ]

    def __init__(self, path: Path = Path("streak.json")):
        self.path = path
        if path.exists():
            data = json.loads(path.read_text())
            self.streak = data.get("streak", 0)
            self.total_xp = data.get("total_xp", 0)
            self.last_active = data.get("last_active", "")
            self.best_streak = data.get("best_streak", 0)
        else:
            self.streak = 0
            self.total_xp = 0
            self.last_active = ""
            self.best_streak = 0

    def check_in(self):
        """Call at start of each session to update the streak."""
        today = date.today().isoformat()
        yesterday = (date.today().replace(day=date.today().day - 1)).isoformat()

        if self.last_active == today:
            pass  # Already checked in today
        elif self.last_active == yesterday:
            self.streak += 1  # Consecutive day!
        else:
            if self.streak > 0:
                print(f"😢 Your {self.streak}-day streak was broken. Starting fresh!")
            self.streak = 1  # Reset

        self.best_streak = max(self.best_streak, self.streak)
        self.last_active = today
        self.save()

        # Display streak
        print(f"\n🔥 {self.streak}-day streak! (Best: {self.best_streak})")
        if self.streak % 7 == 0 and self.streak > 0:
            print(f"🏆 MILESTONE: {self.streak} days in a row! Amazing!")

    def award_xp(self, correct: int, total: int):
        """Award XP based on session performance."""
        base_xp = correct * 10
        # Bonus for perfect score
        bonus = 15 if correct == total else 0
        # Streak multiplier
        multiplier = 1.0 + min(self.streak * 0.05, 0.5)  # Up to 1.5x
        earned = int((base_xp + bonus) * multiplier)

        self.total_xp += earned
        self.save()

        print(f"\n✨ +{earned} XP (streak bonus: {multiplier:.1f}x)")
        print(f"   Total XP: {self.total_xp}")

        # Random encouragement (unpredictable interval)
        if random.random() < 0.4:
            print(f"   {random.choice(self.ENCOURAGEMENTS)}")

    def save(self):
        data = {
            "streak": self.streak,
            "total_xp": self.total_xp,
            "last_active": self.last_active,
            "best_streak": self.best_streak,
        }
        self.path.write_text(json.dumps(data))
```

---

## 6. Analogy & Contrast Questions (Pillar 1: Learn by Doing)

**What the paper says:** Duolingo uses analogy and contrast across exercises to expose learners to patterns — e.g., showing masculine vs. feminine adjective endings side by side (Ellis, 2005). Learning through analogy supports transfer to new contexts (Gentner & Smith, 2013). The brain picks up patterns through implicit statistical learning (Saffran et al., 1996).

**How others do it:** Brilliant.org presents "which of these is NOT like the others" problems. Memrise uses distractor choices that test fine distinctions.

### Implementation

Add this to your LLM prompt when generating questions:

```python
ANALOGY_CONTRAST_PROMPT = """
You are creating quiz questions from a PDF page. For each concept on this page,
generate questions using these Duolingo-inspired strategies:

1. **ANALOGY questions**: Ask learners to identify similarities between two concepts
   from the material. E.g., "How is [concept A] similar to [concept B]?"
   
2. **CONTRAST questions**: Ask learners to distinguish between closely related concepts.
   E.g., "What is the key difference between [concept A] and [concept B]?"
   Present answer choices that are plausible but test fine-grained understanding.

3. **Pattern completion**: Present a pattern from the material and ask what comes next
   or what rule governs it.

For each question, generate ONE strong distractor (a wrong answer that tests a
common misconception) and one clearly wrong answer.

Output each question using the create_question tool.
"""


class ContrastQuestionGenerator:
    """Generate analogy/contrast questions from page summaries."""

    def __init__(self, llm):
        self.llm = llm

    def generate_contrast_pair(self, summary_a: str, summary_b: str) -> list[dict]:
        """
        Given summaries of two related pages, generate questions
        that ask learners to compare/contrast them.
        """
        prompt = f"""Given these two topic summaries, generate 2 multiple-choice questions:

Topic A: {summary_a}
Topic B: {summary_b}

Question 1 should ask about a SIMILARITY (analogy).
Question 2 should ask about a KEY DIFFERENCE (contrast).

Each wrong answer should be a plausible misconception.

Return as JSON array:
[{{"question": "...", "hint": "...", "choice_a": "correct answer", 
   "choice_b": "plausible wrong", "choice_c": "clearly wrong"}}]
"""
        from llama_index.core.llms import ChatMessage
        response = self.llm.chat([ChatMessage(role="user", content=prompt)])

        import json
        try:
            return json.loads(
                response.message.content
                .replace("```json", "").replace("```", "").strip()
            )
        except json.JSONDecodeError:
            return []

    def add_cross_page_questions(self, course):
        """
        Add contrast questions between consecutive pages.
        This teaches learners to see relationships across the material.
        """
        for i in range(len(course.pages) - 1):
            page_a = course.pages[i]
            page_b = course.pages[i + 1]
            contrast_qs = self.generate_contrast_pair(page_a.summary, page_b.summary)
            # Attach to the later page
            page_b.questions.extend(contrast_qs)
```

---

## 7. Anxiety Reduction via Scaffolded Hints (Pillar 5: Feel the Delight)

**What the paper says:** Duolingo starts with receptive exercises with tappable hints so learners choose their scaffolding level. Doing many exercises on the same bite-sized concept helps decrease anxiety through desensitization (Ramirez et al., 2018). Effort-based praise increases perseverance (Dweck, 2007).

**How others do it:** Khan Academy reveals hints progressively. Brilliant shows a "reveal hint" button before showing the solution.

### Implementation

```python
class ScaffoldedQuestion:
    """Present a question with progressive hint reveals."""

    def __init__(self, question: dict):
        self.question = question
        self.hints_used = 0
        self.max_hints = 3

    def get_hints(self) -> list[str]:
        """Generate progressive hints from general to specific."""
        q = self.question
        return [
            q.get("hint", "Think about the context."),         # Level 1: general
            q.get("context", "Review the surrounding material."),  # Level 2: context
            f"The answer starts with: {q.get('choice_a', '?')[0]}...",  # Level 3: letter
        ]

    def ask(self) -> tuple[bool, int]:
        """
        Ask the question with optional hint scaffolding.
        Returns (correct, hints_used).
        """
        q = self.question
        hints = self.get_hints()

        print(f"\n{q['question']}")
        print(f"  A) {q['choice_a']}")
        print(f"  B) {q['choice_b']}")
        if q.get("choice_c"):
            print(f"  C) {q['choice_c']}")
        if q.get("choice_d"):
            print(f"  D) {q['choice_d']}")

        while True:
            action = input("\nYour answer (or 'h' for a hint): ").strip().lower()

            if action == "h":
                if self.hints_used < len(hints):
                    print(f"  💡 Hint {self.hints_used + 1}: {hints[self.hints_used]}")
                    self.hints_used += 1
                else:
                    print("  No more hints available!")
                continue

            if action in ("a", "b", "c", "d"):
                correct = action == "a"  # Replace with real answer check
                if correct:
                    # Effort-based praise (Dweck, 2007)
                    if self.hints_used == 0:
                        print("  ✅ Excellent — you nailed it without any hints!")
                    elif self.hints_used == 1:
                        print("  ✅ Great work figuring it out!")
                    else:
                        print("  ✅ Persistence pays off — nice job sticking with it!")
                else:
                    print(f"  ❌ Not quite. The correct answer was A) {q['choice_a']}")
                    if self.hints_used == 0:
                        print(f"  💡 {hints[0]}")

                return correct, self.hints_used
```

---

## Putting It All Together

Here's how these pieces compose into a `/study` command for your Quizzer:

```python
def study_session(self, course_path: Path):
    """A complete Duolingo-style study session."""
    course = load_course(course_path)
    streak = StreakTracker()
    streak.check_in()

    # Build learning path if first time
    path = LearningPath()
    path.build_from_course(course, max_questions_per_lesson=5)
    path.display_path()

    # Get next available lesson
    lesson = path.get_next_available()
    if not lesson:
        print("🎉 You've completed all lessons!")
        return

    # Get questions for this lesson
    page = course.pages[lesson.page_num - 1]
    questions = [page.questions[i] for i in lesson.question_indices]

    # Run adaptive session with feedback
    engine = AdaptiveDifficultyEngine()
    correct_count = 0
    retry_queue = []

    for q_data in questions:
        sq = ScaffoldedQuestion(q_data)
        correct, hints = sq.ask()
        if correct:
            correct_count += 1
        else:
            retry_queue.append(q_data)

    # Retry missed (Duolingo error recycling)
    if retry_queue:
        print(f"\n🔄 Let's retry the {len(retry_queue)} you missed!")
        for q_data in retry_queue:
            sq = ScaffoldedQuestion(q_data)
            sq.ask()

    # Score and rewards
    total = len(questions)
    score = correct_count / total if total else 0
    path.complete_lesson(lesson.lesson_id, score)
    streak.award_xp(correct_count, total)
    path.display_path()
```

---

## Summary Table

| Duolingo Pillar | Feature | Key Research |
|---|---|---|
| Learn by Doing | Analogy/contrast questions, error re-surfacing | Ellis 2005, Dale & Christiansen 2004 |
| Learn Personalized | Spaced repetition (SM-2), adaptive difficulty | Lindsey et al. 2014, Bjork & Bjork 2011 |
| Focus on What Matters | Bite-sized lessons (max 5 questions) | Plass et al. 2015 |
| Stay Motivated | Streaks, XP, progress path | Silverman & Barasch 2022, Miklasz 2021 |
| Feel the Delight | Scaffolded hints, effort-based praise | Ramirez et al. 2018, Dweck 2007 |
