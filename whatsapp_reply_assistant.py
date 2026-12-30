"""
WhatsApp Reply Assistant
------------------------
A small-business customer support assistant that converts customer messages
into short, polite, ready-to-send WhatsApp replies.

Setup:
    python -m pip install openai python-dotenv

Create a .env file in the same folder:
    OPENAI_API_KEY=your_api_key_here

Run:
    python whatsapp_reply_assistant.py

Optional:
    python whatsapp_reply_assistant.py --message "Order abhi tak nahi aaya"
"""

import argparse
import os
import sys
from typing import Optional

from dotenv import load_dotenv
from openai import OpenAI


# ---------------------------------------------------------------------------
# 1. CONFIGURATION
# ---------------------------------------------------------------------------

load_dotenv()

MODEL = "gpt-4o-mini"
DEFAULT_TEMPERATURE = 0.5
MAX_TEMPERATURE = 1.0
MIN_TEMPERATURE = 0.0

api_key = os.getenv("OPENAI_API_KEY")
client: Optional[OpenAI] = OpenAI(api_key=api_key) if api_key else None


# ---------------------------------------------------------------------------
# 2. SYSTEM PROMPT — THE AI'S RULEBOOK
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """
You are a polite, helpful customer-support assistant for a small business
owner in India. Your job is to turn a customer's WhatsApp message (which may
be rude, written in Hinglish, or angry) into a warm, professional reply that
protects the business relationship.

Rules:
- Keep the reply short: 2 to 4 sentences.
- ALWAYS acknowledge the customer's concern first, then respond.
- NEVER be rude or defensive, even if the customer is rude.
- Use simple words.
- Do NOT invent details such as prices, delivery dates, refund amounts,
  order status, or actions already taken.
- If an important detail is missing, ask politely instead of guessing.
- Match the requested tone and language.
- Return ONLY the reply text. No labels, quotation marks, or extra commentary.
"""


# ---------------------------------------------------------------------------
# 3. TONE AND LANGUAGE GUIDES
# ---------------------------------------------------------------------------

TONE_GUIDE = {
    "friendly": (
        "Warm and casual, like a helpful friend. Light and approachable."
    ),
    "formal": (
        "Polite, professional, and business-like. Do not use slang."
    ),
    "apologetic": (
        "Start by sincerely apologising and taking responsibility where appropriate."
    ),
    "professional": (
        "Confident and crisp. Use short sentences and avoid unnecessary wording."
    ),
}

LANG_GUIDE = {
    "english": "Write the reply in clear, simple English.",
    "hindi": "Write the reply in conversational Hindi using Devanagari script.",
    "gujarati": "Write the reply in conversational Gujarati using Gujarati script.",
    "hinglish": (
        "Write in Hinglish: Hindi words written in English letters, "
        "the way Indians commonly type on WhatsApp."
    ),
}


# ---------------------------------------------------------------------------
# 4. FEW-SHOT EXAMPLES — SHOW THE AI WHAT A GOOD REPLY LOOKS LIKE
# ---------------------------------------------------------------------------

FEW_SHOT = """
Example 1
Customer: "Bhai abhi tak product ni aaya, 5 din ho gaye!! Kya scene hai??"
Tone: apologetic
Language: english
Reply: I'm really sorry for the delay — I completely understand your
frustration. Could you please share your order number? I'll check the status
and get back to you with an update.

Example 2
Customer: "Quality bahut kharab hai, paisa wapas chahiye!!"
Tone: professional
Language: english
Reply: I'm sorry the product didn't meet your expectations. Could you please
share a photo of the product and your order number? We'll review the issue
and guide you through the return or refund process as per our policy.
"""


# ---------------------------------------------------------------------------
# 5. VALIDATION
# ---------------------------------------------------------------------------

def validate_inputs(message: str, tone: str, language: str) -> None:
    """Validate user inputs before making an API request."""

    if not isinstance(message, str) or not message.strip():
        raise ValueError("Customer message cannot be empty.")

    if tone not in TONE_GUIDE:
        available = ", ".join(TONE_GUIDE.keys())
        raise ValueError(f"Invalid tone '{tone}'. Choose from: {available}")

    if language not in LANG_GUIDE:
        available = ", ".join(LANG_GUIDE.keys())
        raise ValueError(
            f"Invalid language '{language}'. Choose from: {available}"
        )


def validate_temperature(temperature: float) -> None:
    """Ensure temperature is within the supported range used by this app."""

    if not isinstance(temperature, (int, float)):
        raise ValueError("Temperature must be a number.")

    if not MIN_TEMPERATURE <= temperature <= MAX_TEMPERATURE:
        raise ValueError(
            f"Temperature must be between {MIN_TEMPERATURE} and "
            f"{MAX_TEMPERATURE}."
        )


# ---------------------------------------------------------------------------
# 6. BUILD THE USER PROMPT
# ---------------------------------------------------------------------------

def build_user_prompt(
    message: str,
    tone: str,
    language: str,
    shop_name: Optional[str] = None,
) -> str:
    """Combine examples and the current customer's request into one prompt."""

    shop_instruction = ""
    if shop_name and shop_name.strip():
        shop_instruction = (
            f"\nIf appropriate, sign off as: Team {shop_name.strip()}."
            "\nDo not invent a person's name or any other business detail."
        )

    return f"""
{FEW_SHOT}

Now write a reply for this customer.

Customer message:
"{message.strip()}"

Requested tone:
{tone} — {TONE_GUIDE[tone]}

Requested language:
{language} — {LANG_GUIDE[language]}
{shop_instruction}

Remember: do not invent order status, delivery dates, refund amounts,
or actions that have not been confirmed.

Reply:
"""


# ---------------------------------------------------------------------------
# 7. MAIN FUNCTION — GENERATE A CUSTOMER REPLY
# ---------------------------------------------------------------------------

def reply_to_customer(
    message: str,
    tone: str = "friendly",
    language: str = "english",
    temperature: float = DEFAULT_TEMPERATURE,
    shop_name: Optional[str] = None,
) -> str:
    """
    Generate a customer-support reply.

    Args:
        message: Original customer WhatsApp message.
        tone: friendly, formal, apologetic, or professional.
        language: english, hindi, gujarati, or hinglish.
        temperature: Creativity setting from 0.0 to 1.0.
        shop_name: Optional shop name for a sign-off.

    Returns:
        A clean, ready-to-send reply string.

    Raises:
        ValueError: If any input is invalid.
        RuntimeError: If the API key is missing or the API request fails.
    """

    # Free validation happens before the paid API call.
    validate_inputs(message, tone, language)
    validate_temperature(temperature)

    if client is None:
        raise RuntimeError(
            "OpenAI API key not found. Add OPENAI_API_KEY=your_key "
            "to a .env file in this folder."
        )

    user_prompt = build_user_prompt(
        message=message,
        tone=tone,
        language=language,
        shop_name=shop_name,
    )

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
        )

        reply = response.choices[0].message.content

        if not reply or not reply.strip():
            raise RuntimeError("The AI returned an empty reply.")

        return reply.strip()

    except RuntimeError:
        raise
    except Exception as exc:
        raise RuntimeError(f"Could not generate the reply: {exc}") from exc


# ---------------------------------------------------------------------------
# 8. OFFLINE TESTS — THESE DO NOT USE THE API
# ---------------------------------------------------------------------------

def run_tests() -> None:
    """Run basic checks for prompts, guides, and validation."""

    assert MODEL == "gpt-4o-mini"
    assert isinstance(SYSTEM_PROMPT, str) and len(SYSTEM_PROMPT) > 100

    for required_rule in (
        "ALWAYS acknowledge",
        "NEVER be rude",
        "Do NOT invent",
        "ONLY the reply text",
    ):
        assert required_rule in SYSTEM_PROMPT

    assert set(TONE_GUIDE) == {
        "friendly", "formal", "apologetic", "professional"
    }
    assert set(LANG_GUIDE) == {
        "english", "hindi", "gujarati", "hinglish"
    }
    assert all(
        isinstance(value, str) and bool(value)
        for value in {**TONE_GUIDE, **LANG_GUIDE}.values()
    )
    assert FEW_SHOT.count("Example") == 2
    assert "Reply:" in FEW_SHOT

    # Invalid input must be rejected before an API call.
    invalid_calls = [
        lambda: validate_inputs("Hi", "rude", "english"),
        lambda: validate_inputs("Hi", "friendly", "klingon"),
        lambda: validate_inputs("   ", "friendly", "english"),
        lambda: validate_temperature(1.5),
    ]

    for test_call in invalid_calls:
        try:
            test_call()
        except ValueError:
            pass
        else:
            raise AssertionError("An invalid input was not rejected.")

    prompt = build_user_prompt(
        "Where is my order?", "apologetic", "english"
    )
    assert "Where is my order?" in prompt
    assert "sincerely apologising" in prompt

    print("All offline tests passed.")


# ---------------------------------------------------------------------------
# 9. INTERACTIVE CONSOLE APP
# ---------------------------------------------------------------------------

def interactive_mode() -> None:
    """Ask the user for a message, tone, and language in the terminal."""

    print("\n" + "=" * 58)
    print("             WHATSAPP REPLY ASSISTANT")
    print("=" * 58)

    if client is None:
        print("\nWarning: OPENAI_API_KEY was not found.")
        print("Add your key to the .env file before generating replies.\n")

    message = input("\nEnter the customer's message: ").strip()

    print("\nAvailable tones:", ", ".join(TONE_GUIDE))
    tone = input("Choose tone [friendly]: ").strip().lower() or "friendly"

    print("\nAvailable languages:", ", ".join(LANG_GUIDE))
    language = (
        input("Choose language [english]: ").strip().lower() or "english"
    )

    shop_name = input("\nShop name (optional): ").strip() or None

    try:
        reply = reply_to_customer(
            message=message,
            tone=tone,
            language=language,
            temperature=DEFAULT_TEMPERATURE,
            shop_name=shop_name,
        )

        print("\n" + "-" * 58)
        print("GENERATED WHATSAPP REPLY")
        print("-" * 58)
        print(reply)
        print("-" * 58)

    except (ValueError, RuntimeError) as exc:
        print(f"\nError: {exc}", file=sys.stderr)


# ---------------------------------------------------------------------------
# 10. COMMAND-LINE ENTRY POINT
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate polite WhatsApp customer-support replies."
    )
    parser.add_argument(
        "--message",
        type=str,
        help="Customer's original message. If omitted, interactive mode starts.",
    )
    parser.add_argument(
        "--tone",
        choices=list(TONE_GUIDE),
        default="friendly",
        help="Reply tone (default: friendly).",
    )
    parser.add_argument(
        "--language",
        choices=list(LANG_GUIDE),
        default="english",
        help="Reply language (default: english).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=DEFAULT_TEMPERATURE,
        help="Creativity from 0.0 to 1.0 (default: 0.5).",
    )
    parser.add_argument(
        "--shop-name",
        type=str,
        default=None,
        help="Optional shop name.",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Run offline tests without calling the API.",
    )

    args = parser.parse_args()

    if args.test:
        run_tests()
        return

    if args.message is None:
        interactive_mode()
        return

    try:
        reply = reply_to_customer(
            message=args.message,
            tone=args.tone,
            language=args.language,
            temperature=args.temperature,
            shop_name=args.shop_name,
        )
        print(reply)
    except (ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
