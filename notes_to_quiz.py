"""
Notes -> Quiz & Flashcard Maker
--------------------------------
Paste class notes, generate multiple-choice questions and flashcards
using the OpenAI API, display them, and save the result as JSON.

Setup:
    pip install -r requirements.txt

Create a .env file in this folder:
    OPENAI_API_KEY=your_api_key_here

Run:
    python notes_to_quiz.py
"""

import json
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI


# Load the API key from the .env file.
load_dotenv()

MODEL = "gpt-4o-mini"
OUTPUT_FILE = "study_pack.json"

SCHEMA_HINT = """
Return ONLY valid JSON in this exact shape:
{
  "mcqs": [
    {
      "question": "string",
      "options": ["option A", "option B", "option C", "option D"],
      "correct_index": 0,
      "explanation": "one short reason why this option is correct"
    }
  ],
  "flashcards": [
    {
      "front": "concept name or short question",
      "back": "answer or definition in 1-2 sentences"
    }
  ]
}
"""


def validate_study_pack(pack, n_mcqs=5, n_cards=5):
    """Check that the AI returned the fields and values our app needs."""
    errors = []

    if not isinstance(pack, dict):
        return ["The response is not a JSON object."]

    mcqs = pack.get("mcqs")
    cards = pack.get("flashcards")

    if not isinstance(mcqs, list):
        errors.append("'mcqs' must be a list.")
    elif len(mcqs) != n_mcqs:
        errors.append(f"Expected {n_mcqs} MCQs, but received {len(mcqs)}.")

    if not isinstance(cards, list):
        errors.append("'flashcards' must be a list.")
    elif len(cards) != n_cards:
        errors.append(f"Expected {n_cards} flashcards, but received {len(cards)}.")

    if isinstance(mcqs, list):
        for number, question in enumerate(mcqs, start=1):
            if not isinstance(question, dict):
                errors.append(f"MCQ {number} must be an object.")
                continue

            if not isinstance(question.get("question"), str):
                errors.append(f"MCQ {number}: question must be text.")

            options = question.get("options")
            if not isinstance(options, list) or len(options) != 4:
                errors.append(f"MCQ {number}: exactly four options are required.")

            correct_index = question.get("correct_index")
            if not isinstance(correct_index, int) or isinstance(correct_index, bool) or not 0 <= correct_index <= 3:
                errors.append(f"MCQ {number}: correct_index must be 0, 1, 2, or 3.")

            if not isinstance(question.get("explanation"), str):
                errors.append(f"MCQ {number}: explanation must be text.")

    if isinstance(cards, list):
        for number, card in enumerate(cards, start=1):
            if not isinstance(card, dict):
                errors.append(f"Flashcard {number} must be an object.")
                continue
            if not isinstance(card.get("front"), str):
                errors.append(f"Flashcard {number}: front must be text.")
            if not isinstance(card.get("back"), str):
                errors.append(f"Flashcard {number}: back must be text.")

    return errors


def make_study_pack(notes, n_mcqs=5, n_cards=5, difficulty="medium", language="English"):
    """Turn class notes into a quiz and flashcards with one API call."""
    if not notes or not notes.strip():
        raise ValueError("Notes are empty. Please paste your class notes.")

    if not 1 <= n_mcqs <= 20:
        raise ValueError("Number of MCQs must be between 1 and 20.")

    if not 1 <= n_cards <= 20:
        raise ValueError("Number of flashcards must be between 1 and 20.")

    if not os.getenv("OPENAI_API_KEY"):
        raise EnvironmentError(
            "OPENAI_API_KEY was not found. Add it to a .env file in this folder."
        )

    client = OpenAI()

    prompt = f"""
You are a careful study assistant. Read the notes below and create:
- {n_mcqs} multiple-choice questions
- {n_cards} flashcards

Difficulty: {difficulty}
Output language: {language}

Rules:
- Use ONLY information present in the notes. Do not add outside facts.
- Cover important concepts, not tiny or irrelevant details.
- Each MCQ must have exactly four plausible options.
- Exactly ONE option must be correct.
- correct_index must be 0, 1, 2, or 3 (A=0, B=1, C=2, D=3).
- Keep each option short and clear.
- Give a brief explanation for the correct answer.
- A flashcard front should be a concept name or short question.
- A flashcard back should contain a concise answer, usually 1-2 sentences.
- If the notes do not contain enough information, make the best possible
  questions from the available content. Do not invent missing facts.

{SCHEMA_HINT}

NOTES:
\"\"\"
{notes}
\"\"\"
"""

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": "Return a valid JSON object only. Follow the requested structure.",
            },
            {"role": "user", "content": prompt},
        ],
        response_format={"type": "json_object"},
        temperature=0.3,
    )

    content = response.choices[0].message.content
    if not content:
        raise RuntimeError("The AI returned an empty response.")

    try:
        pack = json.loads(content)
    except json.JSONDecodeError as error:
        raise RuntimeError("The AI response could not be read as JSON.") from error

    errors = validate_study_pack(pack, n_mcqs, n_cards)
    if errors:
        raise ValueError("The AI response did not match the required format:\\n- " + "\\n- ".join(errors))

    return pack


def show_study_pack(pack, reveal_answers=True):
    """Print questions and flashcards in a readable terminal format."""
    print("\\n" + "=" * 65)
    print(f"QUIZ — {len(pack['mcqs'])} QUESTIONS")
    print("=" * 65)

    for number, question in enumerate(pack["mcqs"], start=1):
        print(f"\\nQ{number}. {question['question']}")
        for index, option in enumerate(question["options"]):
            letter = chr(65 + index)
            print(f"   {letter}. {option}")

        if reveal_answers:
            answer = chr(65 + question["correct_index"])
            print(f"   Correct answer: {answer}. {question['options'][question['correct_index']]}")
            print(f"   Why: {question['explanation']}")

    print("\\n" + "=" * 65)
    print(f"FLASHCARDS — {len(pack['flashcards'])} CARDS")
    print("=" * 65)

    for number, card in enumerate(pack["flashcards"], start=1):
        print(f"\\nCard {number}")
        print(f"Front: {card['front']}")
        print(f"Back : {card['back']}")


def save_study_pack(pack, filename=OUTPUT_FILE):
    """Save the complete study pack as a readable UTF-8 JSON file."""
    output_path = Path(filename)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(pack, file, indent=2, ensure_ascii=False)
    return output_path


def main():
    print("\\nNOTES -> QUIZ & FLASHCARD MAKER")
    print("-" * 40)
    print("Paste your notes below. When finished, enter a line containing only END.\\n")

    lines = []
    while True:
        try:
            line = input()
        except EOFError:
            break

        if line.strip().upper() == "END":
            break
        lines.append(line)

    notes = "\\n".join(lines)

    try:
        question_count = int(input("Number of MCQs (default 5): ").strip() or "5")
        card_count = int(input("Number of flashcards (default 5): ").strip() or "5")
        difficulty = input("Difficulty: easy / medium / hard (default medium): ").strip().lower() or "medium"
        if difficulty not in {"easy", "medium", "hard"}:
            difficulty = "medium"
        language = input("Output language (default English): ").strip() or "English"

        print("\\nGenerating your study pack... Please wait.")
        pack = make_study_pack(
            notes,
            n_mcqs=question_count,
            n_cards=card_count,
            difficulty=difficulty,
            language=language,
        )

        show_study_pack(pack, reveal_answers=True)
        saved_path = save_study_pack(pack)
        print(f"\\nStudy pack saved successfully: {saved_path.resolve()}")

    except (ValueError, EnvironmentError, RuntimeError) as error:
        print(f"\\nError: {error}")
    except Exception as error:
        print(f"\\nSomething went wrong: {error}")
        print("Check your internet connection, API key, and OpenAI API account.")


if __name__ == "__main__":
    main()
