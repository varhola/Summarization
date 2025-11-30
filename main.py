from summarizer import Summarizer
from transformers import pipeline, BartTokenizer, BartForConditionalGeneration, T5Tokenizer

file_names = [
    "dia01sce01.txt",
    "dia02sce01.txt",
    "dia03sce01.txt",
    "dia04sce01.txt",
    "dia05sce01.txt",
    "dia06sce01.txt",
    "dia07sce01.txt",
    "dia08sce01.txt",
    "dia09sce01.txt",
    "dia10sce01.txt",
    "dia11sce01.txt",   
    "dia01sce02.txt",
    "dia02sce02.txt",
    "dia03sce02.txt",
    "dia04sce02.txt",
    "dia05sce02.txt",
    "dia06sce02.txt",
    "dia07sce02.txt",
    "dia08sce02.txt",
    "dia09sce02.txt",
    "dia10sce02.txt",
    "dia11sce02.txt",          
]

model = Summarizer()
bart_model = BartForConditionalGeneration.from_pretrained("facebook/bart-large-cnn")
llm_summarizer = pipeline(task="summarization", model="google/flan-t5-base")

tokenizer = BartTokenizer.from_pretrained("facebook/bart-large-cnn")
t5_tokenizer = T5Tokenizer.from_pretrained("google/flan-t5-base")

for file_name in file_names:
    print("Summarizing: " + file_name)
    file_path = './data/' + file_name

    with open(file_path, 'r') as file:
        text = file.read()

    result = model(text, ratio=0.2)

    file_path = './results/BERTSUM/' + file_name

    with open(file_path, "w") as f:
        f.write(result)
    
    print("Summarized BERTSUM")
    print(" Compression rate: " + str(len(result)/len(text)))

    def summarize_text(text, model, tokenizer, max_chunk_size=1024):
        chunks = [text[i:i+max_chunk_size] for i in range(0, len(text), max_chunk_size)]
        summaries = []
        for chunk in chunks:
            inputs = tokenizer(chunk, max_length=max_chunk_size, return_tensors="pt", truncation=True)
            summary_ids = model.generate(
                inputs["input_ids"],
                max_length=100,
                min_length=50,
                length_penalty=2.0,
                early_stopping=True
            )
            summaries.append(tokenizer.decode(summary_ids[0], skip_special_tokens=True))
        return " ".join(summaries)

    result = summarize_text(text, bart_model, tokenizer)

    file_path = './results/BART/' + file_name

    with open(file_path, "w") as f:
        f.write(result)

    print("Summarized BART")
    print(" Compression rate: " + str(len(result)/len(text)))

    result = ""

    i = 0
    step_size = 1500
    while i < len(text) - step_size:
        result += llm_summarizer(text[i: i+step_size], max_length=100, min_length=80, do_sample=False)[0]['summary_text']
        i += step_size
    result += llm_summarizer(text[i:], max_length=100, min_length=0, do_sample=False)[0]['summary_text']

    file_path = './results/LLM/' + file_name

    with open(file_path, "w") as f:
        f.write(result)

    print("Summarized LLM")
    print(" Compression rate: " + str(len(result)/len(text)))
