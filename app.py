import gradio as gr
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch


MODEL_PATH = "results/checkpoint-8439" 

print("Loading model and tokenizer...")
try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
    print("Model and tokenizer loaded successfully!")
except Exception as e:
    print(f"Error loading model: {e}")
    exit()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

label_map = {0: "Negative", 1: "Positive"}

def predict_sentiment(review_text):
    if not review_text:
        return "" 

    inputs = tokenizer(review_text, return_tensors="pt", truncation=True, padding=True, max_length=512)
    inputs = {key: val.to(device) for key, val in inputs.items()}

    with torch.no_grad():
        logits = model(**inputs).logits
    
    predicted_class_id = torch.argmax(logits, dim=1).item()
    
    return label_map[predicted_class_id]

iface = gr.Interface(
    fn=predict_sentiment,
    inputs=gr.Textbox(
        lines=8, 
        label="Movie Review", 
        placeholder="Enter a movie review here... e.g., 'The movie was absolutely brilliant!'"
    ),
    outputs=gr.Label(
        label="Sentiment"
    ),
    title="🎬 Movie Review Sentiment Analyzer",
    description="An interface to test a fine-tuned sentiment analysis model. Write a review and see if the model thinks it's positive or negative.",
    examples=[
        ["This is the best movie I have ever seen. The acting, plot, and cinematography were all perfect."],
        ["I was so disappointed. The plot was boring and the acting was terrible."],
        ["It was an okay movie, not great but not bad either."],
    ]
)

if __name__ == "__main__":
    iface.launch()