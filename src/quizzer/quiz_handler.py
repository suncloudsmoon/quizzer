from pathlib import Path
import random
import string

from quizzer.quiz_creator import (
    Course, Lesson, Question, TYPE_ORDER,
    TrueFalseQuestion, MultipleChoiceQuestion, MatchingQuestion,
    SortingQuestion, FillInBlankQuestion, OrderingQuestion, FreeRecallQuestion,
)
from quizzer.learner_state import (
    SM2Stats,
    LearnerModel,
    LearnerProgress,
    LessonProgress,
    FullLearnerState,
    FeedbackEngine,
    Feedback,
    Confidence,
    ProcessResult,
)


def get_due_questions(lesson: Lesson, state: FullLearnerState) -> list[tuple[int, Question]]:
    """Return (index, question) for all due/unseen questions."""
    due = []
    for i, question in enumerate(lesson.questions):
        sm2 = state.get_sm2(lesson.id, i, question.difficulty)
        if sm2.is_due:
            due.append((i, question))
    return due


def build_session(lesson: Lesson, state: FullLearnerState, max_questions: int = 8) -> list[tuple[int, Question]]:
    """
    1. Due questions (spaced repetition)
    2. Adaptive difficulty filter (zone of proximal development)
    3. Scaffold ordering (receptive -> productive)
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
        return (TYPE_ORDER.get(type(q).__name__, 99), q.difficulty)

    due.sort(key=sort_key)
    return due


def build_review_session(course: Course, state: FullLearnerState, max_questions: int = 12) -> list[tuple[str, int, Question]]:
    """
    Interleaved review across all completed lessons.
    Returns (lesson_id, question_index, question).
    Mistakes weighted 2x for selection priority.
    """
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

    if not candidates:
        return []

    if len(candidates) <= max_questions:
        selected = [(lid, qi, q) for lid, qi, q, _ in candidates]
    else:
        remaining = list(candidates)
        chosen = []
        while remaining and len(chosen) < max_questions:
            weights = [candidate[3] for candidate in remaining]
            picked = random.choices(remaining, weights=weights, k=1)[0]
            chosen.append(picked)
            remaining.remove(picked)
        selected = [(lid, qi, q) for lid, qi, q, _ in chosen]

    random.shuffle(selected)
    return selected


# ── UI Functions ──────────────────────────────────────────────────────────────


def show_streak(progress: LearnerProgress):
    """Display streak and level info at session start."""
    if progress.current_streak > 1:
        print(f"\nStreak: {progress.current_streak} days! (Longest: {progress.longest_streak})")
    print(f"Level {progress.level} | {progress.total_xp} XP")
    print()


def prompt_action(
    available: list[tuple[int, Lesson]],
    completed: list[tuple[int, Lesson]],
) -> tuple:
    """Show menu and return ('lesson', index), ('review',), or ('quit',)."""
    print("--- What would you like to do? ---")
    if available:
        print("Available lessons:")
        for idx, lesson in available:
            print(f"  [{idx + 1}] {lesson.summary[:80]}")
    if completed:
        print(f"  [r] Review completed lessons ({len(completed)} available)")
    print("  [q] Quit")
    print()

    while True:
        choice = input("Choose: ").strip().lower()
        if choice == "q":
            return ("quit",)
        if choice == "r" and completed:
            return ("review",)
        try:
            num = int(choice) - 1
            for idx, _lesson in available:
                if idx == num:
                    return ("lesson", idx)
        except ValueError:
            pass
        print("Invalid choice, try again.")


def present_question(question: Question, current: int = 0, total: int = 0) -> object:
    """
    Present a question in the terminal and collect the user's answer.
    Returns a normalized answer suitable for check_answer().
    """
    print()
    if current and total:
        print(f"  [{current}/{total}]")
    print(f"  Context: {question.context}")
    print()

    if isinstance(question, TrueFalseQuestion):
        print(f"  True or False: {question.statement}")
        true_answers = {"t", "true", "yes", "y", "1"}
        false_answers = {"f", "false", "no", "n", "0"}
        while True:
            raw = input("  Your answer (t/f): ").strip().lower()
            if raw in true_answers:
                return True
            if raw in false_answers:
                return False
            print("  Please enter t/true or f/false.")

    if isinstance(question, MultipleChoiceQuestion):
        print(f"  {question.question}")
        choices = [question.correct_answer] + list(question.distractors)
        random.shuffle(choices)
        labels = string.ascii_uppercase[:len(choices)]
        for label, text in zip(labels, choices):
            print(f"    {label}) {text}")
        while True:
            raw = input("  Your answer (letter): ").strip().upper()
            if raw in labels:
                idx = ord(raw) - ord("A")
                return choices[idx]
            print("  Please enter a valid letter.")

    if isinstance(question, MatchingQuestion):
        print(f"  {question.instruction}")
        left = [p[0] for p in question.pairs]
        right = [p[1] for p in question.pairs]
        shuffled_right = list(right)
        random.shuffle(shuffled_right)
        print()
        for i, term in enumerate(left, 1):
            print(f"    {i}. {term}")
        print()
        for j, label in enumerate(string.ascii_uppercase[:len(shuffled_right)]):
            print(f"    {label}. {shuffled_right[j]}")
        print()
        print("  Match each number to a letter (e.g. 1A 2C 3B):")
        raw = input("  Your matches: ").strip().upper()
        # Parse into list of (term, chosen_definition)
        user_pairs = []
        try:
            for token in raw.split():
                num = int(token[:-1]) - 1
                letter_idx = ord(token[-1]) - ord("A")
                user_pairs.append((left[num], shuffled_right[letter_idx]))
        except (IndexError, ValueError):
            pass
        return user_pairs

    if isinstance(question, SortingQuestion):
        print(f"  {question.instruction}")
        all_items = []
        for items in question.categories.values():
            all_items.extend(items)
        random.shuffle(all_items)
        categories = list(question.categories.keys())
        print()
        for i, cat in enumerate(categories, 1):
            print(f"    Category {i}: {cat}")
        print()
        for j, item in enumerate(all_items, 1):
            print(f"    {j}. {item}")
        print()
        print("  For each item, type its category number (e.g. 1 2 1 2 3):")
        raw = input("  Your sorting: ").strip()
        # Build dict of {category_name: [items]}
        user_sorting = {cat: [] for cat in categories}
        try:
            nums = raw.split()
            for item, cat_str in zip(all_items, nums):
                cat_idx = int(cat_str) - 1
                user_sorting[categories[cat_idx]].append(item)
        except (IndexError, ValueError):
            pass
        return user_sorting

    if isinstance(question, FillInBlankQuestion):
        print(f"  {question.sentence_with_blank}")
        if question.hint:
            print(f"    Hint: {question.hint}")
        return input("  Fill in the blank: ").strip()

    if isinstance(question, OrderingQuestion):
        print(f"  {question.instruction}")
        items = list(question.items_in_correct_order)
        random.shuffle(items)
        print()
        for i, item in enumerate(items, 1):
            print(f"    {i}. {item}")
        print()
        print("  Type the correct order as numbers (e.g. 3 1 2 4):")
        raw = input("  Your order: ").strip()
        # Convert to ordered list of item strings
        ordered = []
        try:
            for n in raw.split():
                ordered.append(items[int(n) - 1])
        except (IndexError, ValueError):
            pass
        return ordered

    if isinstance(question, FreeRecallQuestion):
        print(f"  {question.question}")
        return input("  Your answer: ").strip()

    return input("  Your answer: ").strip()


def check_answer(question: Question, user_answer: object) -> bool:
    """Check a normalized answer returned by present_question()."""
    if isinstance(question, TrueFalseQuestion):
        return user_answer == question.correct_answer

    if isinstance(question, MultipleChoiceQuestion):
        return user_answer == question.correct_answer

    if isinstance(question, MatchingQuestion):
        if not isinstance(user_answer, list):
            return False
        if len(user_answer) != len(question.pairs):
            return False
        correct = {term: defn for term, defn in question.pairs}
        return all(correct.get(t) == d for t, d in user_answer)

    if isinstance(question, SortingQuestion):
        if not isinstance(user_answer, dict):
            return False
        for cat, items in question.categories.items():
            if set(user_answer.get(cat, [])) != set(items):
                return False
        return True

    if isinstance(question, FillInBlankQuestion):
        answer_lower = str(user_answer).lower()
        if answer_lower == question.correct_answer.lower():
            return True
        return any(alt.lower() == answer_lower for alt in question.accept_alternatives)

    if isinstance(question, OrderingQuestion):
        return list(user_answer) == list(question.items_in_correct_order)

    if isinstance(question, FreeRecallQuestion):
        answer_lower = str(user_answer).lower()
        matched = sum(1 for c in question.key_concepts if c.lower() in answer_lower)
        return matched >= max(1, len(question.key_concepts) // 2)

    return False


def ask_confidence() -> Confidence:
    """Prompt the user for their confidence level."""
    print()
    print("  How confident were you?")
    print("    1) Guessing  2) Unsure  3) Confident  4) Certain")
    mapping = {
        "1": Confidence.GUESSING,
        "2": Confidence.UNSURE,
        "3": Confidence.CONFIDENT,
        "4": Confidence.CERTAIN,
    }
    while True:
        choice = input("  Confidence (1-4): ").strip()
        if choice in mapping:
            return mapping[choice]
        print("  Please enter 1-4.")


def show_message(msg: str):
    print(f"\n{msg}\n")


def show_feedback(feedback: Feedback):
    print(f"\n  {feedback.message}")
    if feedback.show_explanation and feedback.explanation:
        print(f"  Explanation: {feedback.explanation}")


def show_xp(xp: int, label: str = "XP earned"):
    if xp > 0:
        print(f"  +{xp} {label}")


def show_lesson_complete(praise: str, correct: int, total: int):
    print()
    print(f"--- Session Complete: {correct}/{total} correct ---")
    print(f"  {praise}")
    print()


# ── Core Logic ────────────────────────────────────────────────────────────────


def process_answer(
    lesson: Lesson,
    question_idx: int,
    question: Question,
    was_correct: bool,
    confidence: Confidence,
    state: FullLearnerState,
    feedback_engine: FeedbackEngine,
) -> ProcessResult:
    """
    Process one answer. Updates only the FullLearnerState.
    The Course object is never touched.
    """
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


def serve_course(course: Course, state: FullLearnerState):
    """Main entry point for serving the course."""
    feedback_engine = FeedbackEngine()
    state.progress.start_session()
    state.update_lesson_statuses(course)

    show_streak(state.progress)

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

        # Lesson mode
        if action[0] == "lesson":
            lesson = course.lessons[action[1]]
            session = build_session(lesson, state)

            if not session:
                show_message("Nothing to review in this lesson right now!")
                continue

            correct_count = 0
            mistakes = []

            for q_num, (question_idx, question) in enumerate(session, 1):
                user_answer = present_question(question, q_num, len(session))
                was_correct = check_answer(question, user_answer)
                confidence = ask_confidence()

                result = process_answer(
                    lesson, question_idx, question, was_correct, confidence, state, feedback_engine
                )
                show_feedback(result.feedback)
                show_xp(result.xp_earned)
                input("\n  Press Enter to continue...")

                if was_correct:
                    correct_count += 1
                else:
                    mistakes.append((question_idx, question))

            # Resurface mistakes
            if mistakes:
                show_message("Let's revisit the ones you missed...")
                for m_num, (mquestion_idx, mquestion) in enumerate(mistakes, 1):
                    user_answer = present_question(mquestion, m_num, len(mistakes))
                    was_correct = check_answer(mquestion, user_answer)

                    sm2 = state.get_sm2(lesson.id, mquestion_idx, mquestion.difficulty)
                    if was_correct:
                        sm2.update(3)
                        state.get_lesson_progress(lesson.id).record_correct(mquestion_idx)
                        correct_count += 1
                    else:
                        sm2.update(1)
                    show_feedback(feedback_engine.generate(mquestion, was_correct, Confidence.UNSURE))
                    input("\n  Press Enter to continue...")

            # End of lesson (outside the mistakes loop)
            praise = feedback_engine.session_praise(correct_count, len(session))
            show_lesson_complete(praise, correct_count, len(session))

            if not mistakes:
                bonus = state.progress.award_xp(correct=False, lesson_perfect=True)
                show_xp(bonus, label="Perfect lesson bonus!")

        # Review mode
        elif action[0] == "review":
            review_items = build_review_session(course, state)
            if not review_items:
                show_message("Nothing to review yet - keep learning!")
                continue

            correct_count = 0
            for r_num, (lesson_id, question_idx, question) in enumerate(review_items, 1):
                lesson = next(l for l in course.lessons if l.id == lesson_id)
                user_answer = present_question(question, r_num, len(review_items))
                was_correct = check_answer(question, user_answer)
                confidence = ask_confidence()

                result = process_answer(
                    lesson, question_idx, question, was_correct, confidence, state, feedback_engine
                )
                show_feedback(result.feedback)
                show_xp(result.xp_earned)
                input("\n  Press Enter to continue...")
                if was_correct:
                    correct_count += 1

            praise = feedback_engine.session_praise(correct_count, len(review_items))
            show_lesson_complete(praise, correct_count, len(review_items))

        state.update_lesson_statuses(course)

    return state
