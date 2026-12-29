import json

DEFINITIONS = {
    "brand": "the brand or maker's name",
    "material": "what the product is made of",
    "item_form": "the physical form, such as cream, liquid, stick or powder",
    "hair_type": "the hair type or texture, such as curly, straight or dry",
    "color": "the product's color",
}
SYSTEM = (
    "You extract product details from text. Use only what the text says and "
    "copy its wording. If the text does not give a value, use null. Reply with "
    "one JSON object containing exactly the requested keys, and nothing else."
)


def user_message(ex):
    fields = "\n".join(f"- {k}: {DEFINITIONS[k]}" for k in ex["answer"])
    return f"Keys to extract:\n{fields}\n\nProduct text:\n{ex['text']}"


def answer_json(ex):
    return json.dumps(ex["answer"], ensure_ascii=False)


def build_messages(ex, shots=()):
    """The prompt without the answer. `shots` are solved training examples."""
    messages = [{"role": "system", "content": SYSTEM}]
    for shot in shots:
        messages.append({"role": "user", "content": user_message(shot)})
        messages.append({"role": "assistant", "content": answer_json(shot)})
    messages.append({"role": "user", "content": user_message(ex)})
    return messages