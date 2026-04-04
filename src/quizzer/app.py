from pathlib import Path

from llama_index.core import Settings
from llama_index.llms.openai_like import OpenAILike
from pydantic import BaseModel

from quizzer import paths
from quizzer.learner_state import FullLearnerState
from quizzer.quiz_creator import QuizCreator, load_course
from quizzer.quiz_handler import serve_course


class Config(BaseModel):
    base_url: str
    api_key: str
    model: str


class Quizzer:

    def __init__(self):
        self.config_path = paths.config_file()
        self.courses_dir = paths.courses_dir()
        self.progress_dir = paths.progress_dir()

        if not self.config_path.exists():
            base_url = input("Base URL: ")
            api_key = input("API Key: ")
            model = input("Model: ")

            self.config = Config(base_url=base_url, api_key=api_key, model=model)
            self.save()
        else:
            contents = self.config_path.read_text(encoding="utf-8")
            self.config = Config.model_validate_json(contents)

        Settings.llm = OpenAILike(
            model=self.config.model,
            api_base=self.config.base_url,
            api_key=self.config.api_key,
            is_function_calling_model=True,
            is_chat_model=True,
            timeout=180,
        )

        self.quiz_creator = QuizCreator(self.courses_dir)

    def save(self):
        self.config_path.write_text(data=self.config.model_dump_json(), encoding="utf-8")

    def settings(self):
        fields = list(Config.model_fields)
        print("Current settings:")
        for i, key in enumerate(fields, 1):
            print(f"  [{i}] {key}: {getattr(self.config, key)}")
        print(f"  [0] Back")

        choice = input("Select a setting to change (0 to cancel): ").strip()
        try:
            idx = int(choice)
        except ValueError:
            print("Invalid choice.")
            return
        if idx == 0:
            return
        if not (1 <= idx <= len(fields)):
            print("Invalid choice.")
            return

        key = fields[idx - 1]
        new_value = input(f"New value for {key}: ").strip()
        if not new_value:
            print("No change.")
            return

        setattr(self.config, key, new_value)
        self.save()
        Settings.llm = OpenAILike(
            model=self.config.model,
            api_base=self.config.base_url,
            api_key=self.config.api_key,
            is_function_calling_model=True,
            is_chat_model=True,
            timeout=180,
        )
        print(f"Updated {key}.")

    def print_help(self):
        commands = {
            "/create": "Generate a course from a PDF",
            "/study": "Study an existing course",
            "/settings": "View or change settings (LLM endpoint, API key, model)",
            "/help": "Prints all the commands available to the user",
        }

        print("Commands:")
        for command, value in commands.items():
            print(f"\t{command}: {value}")
        print()

    def run(self):
        while True:
            try:
                user_input = input(">>> ")

                components = user_input.split()
                if not components:
                    continue
                command = components[0]
                if command == "/help":
                    self.print_help()
                elif command == "/create":
                    pdf_path = input("Enter PDF path: ").replace("'", "")
                    save_path = self.quiz_creator.create_course_for_pdf(pdf_path=Path(pdf_path))
                    print(
                        f"Successfully created course. Check it out in {save_path}."
                    )
                elif command == "/settings":
                    self.settings()
                elif command == "/study":
                    course_files = sorted(self.courses_dir.rglob("course.json"))
                    if not course_files:
                        print("No courses found. Use /create first.")
                        continue

                    in_progress = []
                    new_courses = []
                    for cf in course_files:
                        course_id = cf.parent.name
                        state_path = self.progress_dir / f"{course_id}.json"
                        if state_path.exists():
                            in_progress.append(cf)
                        else:
                            new_courses.append(cf)

                    ordered = in_progress + new_courses

                    print("Available courses:")
                    for i, cf in enumerate(ordered, 1):
                        label = "in progress" if cf in in_progress else "new"
                        course = load_course(cf)
                        summary = course.lessons[0].summary if course.lessons else "Empty course"
                        # First sentence only
                        first_sentence = summary.split(". ")[0]
                        print(f"  [{i}] {first_sentence} ({label})")

                    while True:
                        choice = input("Choose a course: ").strip()
                        try:
                            idx = int(choice) - 1
                            if 0 <= idx < len(ordered):
                                break
                        except ValueError:
                            pass
                        print("Invalid choice, try again.")

                    course_path = ordered[idx]
                    course_id = course_path.parent.name
                    course = load_course(course_path)
                    state_path = self.progress_dir / f"{course_id}.json"
                    state = FullLearnerState.load(state_path)
                    state = serve_course(course, state)
                    state.save(state_path)
                    print("Progress saved.")
                else:
                    raise ValueError(f"unknown command {command}")

            except KeyboardInterrupt:
                break
            except Exception as err:
                print(err)


def main():
    quizzer = Quizzer()
    quizzer.run()


if __name__ == "__main__":
    main()
