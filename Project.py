import os
import base64
from typing import Optional, Tuple
from openai import OpenAI
from config import OPENAI_API_KEY

client = OpenAI(api_key=OPENAI_API_KEY)

MODEL = "gpt-4.1-mini" 


def data_url(b: bytes) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(b).decode("utf-8")


def query_caption(image_bytes: bytes) -> Tuple[Optional[str], Optional[str]]:
    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Give a short caption for this image."},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": data_url(image_bytes),
                            },
                        },
                    ],
                }
            ],
            max_tokens=60,
            temperature=0.2,
        )

        if response.choices and response.choices[0].message.content:
            caption = response.choices[0].message.content.strip()
            return caption, None

        return None, "No caption returned."

    except Exception as e:
        return None, "OpenAI API error: {}".format(e)


def main():
    image_name = input(
        "Enter the image filename (example: photo.jpg): "
    ).strip()

    if not image_name:
        print("No image name provided. Exiting.")
        return

    if not os.path.isfile(image_name):
        print("File '{}' does not exist in this folder.".format(image_name))
        return

    if not image_name.lower().endswith((".jpg", ".jpeg", ".png")):
        print("File must be a .jpg, .jpeg, or .png image.")
        return

    print("\nProcessing: {}".format(image_name))

    try:
        with open(image_name, "rb") as img_file:
            image_bytes = img_file.read()
    except Exception as e:
        print("Could not load image. Error: {}".format(e))
        return

    cap, err = query_caption(image_bytes)

    if err:
        print("[API Error] {}".format(err))
        return

    print("Caption: {}".format(cap))

    output_file = "caption_output.txt"
    with open(output_file, "w", encoding="utf-8") as f:
        f.write("{}: {}\n".format(image_name, cap))

    print("\nCaption saved to: {}".format(output_file))


if __name__ == "__main__":
    main()