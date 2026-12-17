
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from rag import search_documents

# -----------------------------
# MODEL CONFIGURATION
# -----------------------------

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("Tokenizer ачаалж байна...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

print("Model ачаалж байна...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
    device_map=DEVICE,
    use_kernels=False
)

model.eval()

print("\nUniBot бэлэн боллоо!")


# -----------------------------
# RETRIEVAL
# -----------------------------



def retrieve_context(question):
    results = search_documents(question, top_k=3)

    if not results:
        return None, []

    best_result = results[0]

    if best_result.get("score", 0) < 0.60:
        return None, []

    document_id = best_result.get("id")

    # Ижил баримтын олдсон chunk-үүдийг сонгоно.
    related_results = [
        result for result in results
        if result.get("id") == document_id
    ]

    # Эх баримтын дарааллаар эрэмбэлнэ.
    related_results.sort(
        key=lambda x: x.get("start_position", 0)
    )

    # Overlap хэсгүүдийг давхардуулахгүй нэгтгэнэ.
    context = ""

    for result in related_results:
        content = result.get("content", "")

        if not context:
            context = content
        else:
            overlap = min(80, len(context), len(content))
            context += content[overlap:]

    return context, [best_result]



# -----------------------------
# LLM GENERATION
# -----------------------------

def generate_answer(question, context):
    system_prompt = """
Чи UniBot нэртэй ШУТИС-ийн оюутнуудад туслах AI туслах юм.

Дараах дүрмийг баримтал:
1. Зөвхөн монгол хэлээр хариул.
2. Товч бөгөөд ойлгомжтой бич.
3. Өгөгдсөн мэдээлэлд байхгүй баримтыг зохиож болохгүй.
4. Мэдээлэл хүрэлцэхгүй бол тодорхой хэл.
5. 2-3 өгүүлбэрээс хэтрүүлэхгүй байхыг хичээ.
"""

    user_prompt = f"""
Асуулт:
{question}

Баталгаатай мэдээлэл:
{context}

Даалгавар:
Дээрх мэдээллээс асуултад шууд хамаарах хэсгийг ашиглан хариул.
Монгол хэлээр 2-3 өгүүлбэрээр бич.
Мэдээлэлд байхгүй зүйл нэмж болохгүй.
"""

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    ).to(DEVICE)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=100,
            do_sample=False,
            repetition_penalty=1.15,
            no_repeat_ngram_size=3,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id
        )

    generated_tokens = outputs[0][inputs["input_ids"].shape[1]:]

    answer = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
    ).strip()

    return answer


# -----------------------------
# MAIN CHAT FUNCTION
# -----------------------------


def ask_unibot(question):
    context, sources = retrieve_context(question)

    if not context:
        return (
            "Энэ асуултад хариулах хангалттай "
            "мэдээлэл одоогоор мэдээллийн санд алга байна.",
            []
        )

    # LLM-ээр хариулт үүсгэх оролдлого
    generated_answer = generate_answer(question, context)

    # Найдвартай эх сурвалжийн мэдээллийг үндсэн хариулт болгоно.
    answer = (
        "Мэдээллийн сангаас олдсон мэдээлэл:\n\n"
        + context
    )

    return answer, sources



# -----------------------------
# CHAT INTERFACE
# -----------------------------

if __name__ == "__main__":

    print("\n========== UniBot ==========")
    print("Асуултаа бичнэ үү. Гарахын тулд exit гэж бичнэ үү.\n")

    while True:
        question = input("Та UniBot-оос юу асуух вэ? ")

        if question.lower().strip() == "exit":
            print("UniBot зогслоо.")
            break

        if not question.strip():
            continue

        answer, sources = ask_unibot(question)

        print("\n========== UniBot ==========")
        print(answer)

        if sources:
            print("\n========== Эх сурвалж ==========")

            for source in sources:
                print(f"- Баримтын ID: {source.get('id', 'Тодорхойгүй')}")
                print(f"- Баримтын нэр: {source.get('title', 'Тодорхойгүй')}")
                print(f"- Эх сурвалж: {source.get('source', 'Тодорхойгүй')}")
                print(f"- Холбоос: {source.get('url', 'Тодорхойгүй')}")

        print("\n")
