# Notes → Quiz & Flashcard Maker

A beginner-friendly Python project that turns class notes into multiple-choice
questions and flashcards using the OpenAI API. It saves the generated study pack
as `study_pack.json`.

## 1. Requirements
- Python 3.9 or newer
- An OpenAI API key
- Internet connection

## 2. Install packages
Open a terminal in this project folder and run:

```bash
pip install -r requirements.txt
```

## 3. Add your API key
Copy `.env.example` and rename the copy to `.env`.
Open `.env` and replace the example value:

```text
OPENAI_API_KEY=your_real_api_key_here
```

Keep `.env private. Do not upload it to GitHub or share it.

## 4. Run
```bash
python notes_to_quiz.py
```

Paste your notes, then type `END` on a new line. Choose the number of questions,
flashcards, difficulty, and output language. The generated content is printed
in the terminal and saved to `study_pack.json`.

## Project files
- `notes_to_quiz.py` — complete application code
- `requirements.txt` — required Python packages
- `.env.example` — example environment-variable file
- `README.md` — setup and run instructions

## Notes
The project uses one OpenAI API request per generated study pack. API usage may
incur charges depending on your account and model availability. The app asks
the model to use only the supplied notes, but generated answers should still be
reviewed for accuracy before studying.
