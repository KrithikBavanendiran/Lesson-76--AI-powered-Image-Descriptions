import requests
import time
from config import HF_API_KEY

API_URL = "https://api-inference.huggingface.co/models/Salesforce/blip-image-captioning-base"

HEADERS = {
    "Authorization": f"Bearer {HF_API_KEY}"
}

def print_box(title, content, icon="✨"):
    width = max(len(title), *(len(line) for line in content)) + 4
    print("\n" + "┏" + "━" * width + "┓")
    print(f"┃ {icon} {title.ljust(width - 2)} ┃")
    print("┣" + "━" * width + "┫")
    for line in content:
        print(f"┃ {line.ljust(width)} ┃")
    print("┗" + "━" * width + "┛\n")


def caption_image():
    image_path = input("🖼️ Enter image name (default: test.jpg): ").strip() or "test.jpg"

    # Load image
    try:
        with open(image_path, "rb") as f:
            image_data = f.read()
    except Exception as e:
        print_box("File Error", [f"Could not load: {image_path}", str(e)], "❌")
        return

    print("⏳ Generating caption...")

    # Retry logic (for model loading)
    for attempt in range(3):
        try:
            response = requests.post(API_URL, headers=HEADERS, data=image_data, timeout=60)
        except requests.RequestException as e:
            print_box("Request Failed", [str(e)], "❌")
            return

        # Try parsing JSON
        try:
            result = response.json()
        except Exception:
            print_box("Invalid Response", ["Got non-JSON response (likely HTML error)", response.text[:200]], "⚠️")
            return

        # Handle model loading case
        if isinstance(result, dict) and "error" in result:
            if "loading" in result["error"].lower():
                print("⏳ Model is loading... retrying in 5 seconds")
                time.sleep(5)
                continue
            else:
                print_box("API Error", [result["error"]], "⚠️")
                return

        # Extract caption
        try:
            caption = result[0]["generated_text"]
            print_box(
                "Caption Generated 🎉",
                [
                    f"🖼️ Image  : {image_path}",
                    "📝 Caption:",
                    f"   {caption}"
                ],
                "🤖"
            )
            return
        except Exception:
            print_box("Parsing Error", [str(result)], "⚠️")
            return

    print_box("Failed", ["Model did not respond after retries"], "❌")


def main():
    caption_image()


if __name__ == "__main__":
    main()