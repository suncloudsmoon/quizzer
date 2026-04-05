import sys
import types
import unittest
import random
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def install_module_stubs():
    llama_index = types.ModuleType("llama_index")
    core = types.ModuleType("llama_index.core")
    core.Settings = types.SimpleNamespace(llm=None)

    llms = types.ModuleType("llama_index.core.llms")

    class ChatMessage:
        def __init__(self, role=None, blocks=None):
            self.role = role
            self.blocks = blocks or []

    class ImageBlock:
        def __init__(self, url=None):
            self.url = url

    class TextBlock:
        def __init__(self, text=None):
            self.text = text

    llms.ChatMessage = ChatMessage
    llms.ImageBlock = ImageBlock
    llms.TextBlock = TextBlock

    openai_like = types.ModuleType("llama_index.llms.openai_like")
    openai_like.OpenAILike = object

    fitz = types.ModuleType("fitz")
    fitz.open = lambda *args, **kwargs: None

    tqdm_mod = types.ModuleType("tqdm")
    tqdm_mod.tqdm = lambda iterable, *args, **kwargs: iterable

    sys.modules.update(
        {
            "llama_index": llama_index,
            "llama_index.core": core,
            "llama_index.core.llms": llms,
            "llama_index.llms.openai_like": openai_like,
            "fitz": fitz,
            "tqdm": tqdm_mod,
        }
    )

    return core


CORE = install_module_stubs()

from quizzer.learner_state import FeedbackEngine  # noqa: E402
from quizzer.learner_state import FullLearnerState  # noqa: E402
from quizzer.quiz_creator import (  # noqa: E402
    Course,
    Lesson,
    PageAnalysis,
    QuestionInfo,
    QuizCreator,
    TrueFalseQuestion,
)
from quizzer.quiz_handler import build_review_session, present_question  # noqa: E402


class FailingStructuredLLM:
    def complete(self, prompt):
        raise RuntimeError("LLM unavailable")


class FailingLLM:
    def as_structured_llm(self, output_cls):
        return FailingStructuredLLM()


class RegressionTests(unittest.TestCase):
    def test_session_praise_falls_back_when_llm_fails(self):
        CORE.Settings.llm = FailingLLM()

        praise = FeedbackEngine().session_praise(correct_count=3, total=5)

        self.assertEqual(
            praise,
            "You kept showing up for the hard parts, and that effort is exactly how understanding grows.",
        )

    def test_continued_page_recommendations_merge_counts_across_pages(self):
        creator = QuizCreator(Path("/tmp"))
        page_analysis = [
            PageAnalysis(
                page_type="content",
                suggested_question_types_and_count=[
                    QuestionInfo(question_type="multiple_choice", question_count=2),
                    QuestionInfo(question_type="true_false", question_count=1),
                ],
            ),
            PageAnalysis(
                page_type="mixed",
                suggested_question_types_and_count=[
                    QuestionInfo(question_type="multiple_choice", question_count=1),
                    QuestionInfo(question_type="free_recall", question_count=2),
                ],
                continues_from_previous=True,
            ),
        ]

        merged = creator.merge_question_recommendations(page_analysis)

        self.assertEqual(
            merged,
            [
                QuestionInfo(question_type="multiple_choice", question_count=3),
                QuestionInfo(question_type="true_false", question_count=1),
                QuestionInfo(question_type="free_recall", question_count=2),
            ],
        )

    def test_true_false_reprompts_until_input_is_valid(self):
        question = TrueFalseQuestion(
            context="ctx",
            statement="The sky is blue.",
            correct_answer=True,
            hint="",
            explanation="",
            difficulty=0.2,
        )

        with patch("builtins.input", side_effect=["maybe", "", "t"]):
            self.assertTrue(present_question(question))

    def test_review_session_samples_without_duplicate_questions(self):
        questions = [
            TrueFalseQuestion(
                context=f"ctx-{i}",
                statement=f"Statement {i}",
                correct_answer=True,
                hint="",
                explanation="",
                difficulty=0.2,
            )
            for i in range(3)
        ]
        lesson = Lesson(id="lesson-1", summary="summary", questions=questions, pages=[], page_nums=[])
        course = Course(id="course-1", lessons=[lesson])
        state = FullLearnerState()
        state.get_lesson_progress("lesson-1").status = "completed"

        for idx, question in enumerate(questions):
            state.get_sm2("lesson-1", idx, question.difficulty).next_review = "2000-01-01T00:00:00"

        random.seed(0)
        selected = build_review_session(course, state, max_questions=2)

        self.assertEqual(len(selected), 2)
        self.assertEqual(
            len({(lesson_id, question_idx) for lesson_id, question_idx, _question in selected}),
            2,
        )


if __name__ == "__main__":
    unittest.main()
