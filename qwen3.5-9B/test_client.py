#!/usr/bin/env python3
"""
Qwen3.5-9B Test Client
Tests the vLLM deployment using OpenAI-compatible API with streaming output.
"""

import time
from openai import OpenAI


def create_client(base_url: str = "http://localhost:8000/v1"):
    """Create OpenAI client for vLLM API."""
    return OpenAI(
        api_key="sk-",  # vLLM doesn't require a real API key
        base_url=base_url
    )


def test_streaming_completion(client: OpenAI, model: str = "Qwen/Qwen3.5-9B"):
    """Test streaming text completion."""
    print("\n" + "=" * 60)
    print("Testing Streaming Text Completion")
    print("=" * 60)

    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "请用中文简要介绍什么是虚假说话人视频检测？"}
    ]

    print(f"\nUser: {messages[-1]['content']}\n")
    print("Assistant: ", end="", flush=True)

    start_time = time.time()
    first_token_time = None
    total_tokens = 0

    response = client.chat.completions.create(
        model=model,
        messages=messages,
        stream=True,
        temperature=0.7,
        max_tokens=512
    )

    for chunk in response:
        if first_token_time is None:
            first_token_time = time.time()
            print(f"[First token: {first_token_time - start_time:.2f}s]", end=" ")

        if chunk.choices[0].delta.content:
            print(chunk.choices[0].delta.content, end="", flush=True)
            total_tokens += 1

    elapsed = time.time() - start_time
    print(f"\n\n[Streaming completed in {elapsed:.2f}s, ~{total_tokens / elapsed:.1f} tokens/s]")


def test_multimodal_input(client: OpenAI, model: str = "Qwen/Qwen3.5-9B"):
    """Test multimodal (vision-language) input if applicable."""
    print("\n" + "=" * 60)
    print("Testing Multimodal Input (Vision-Language)")
    print("=" * 60)

    # Test with a sample image URL (you can replace with your own)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "这张图片中显示的是什么内容？"},
                {
                    "type": "image_url",
                    "image_url": {"url": "https://qianwen-res.oss-accelerate.aliyuncs.com/logo_qwen3.5.png"}
                }
            ]
        }
    ]

    print("\nUser: [Image] + 这张图片中显示的是什么内容？\n")
    print("Assistant: ", end="", flush=True)

    start_time = time.time()

    response = client.chat.completions.create(
        model=model,
        messages=messages,
        stream=True,
        temperature=0.7,
        max_tokens=512
    )

    first_token_time = None
    for chunk in response:
        if first_token_time is None:
            first_token_time = time.time()
            print(f"[First token: {first_token_time - start_time:.2f}s]", end=" ")

        if chunk.choices[0].delta.content:
            print(chunk.choices[0].delta.content, end="", flush=True)

    elapsed = time.time() - start_time
    print(f"\n\n[Multimodal response completed in {elapsed:.2f}s]")


def test_non_streaming_completion(client: OpenAI, model: str = "Qwen/Qwen3.5-9B"):
    """Test non-streaming completion for comparison."""
    print("\n" + "=" * 60)
    print("Testing Non-Streaming Completion")
    print("=" * 60)

    messages = [
        {"role": "user", "content": "Write a Python function to check if a string is a valid palindrome."}
    ]

    print(f"\nUser: {messages[-1]['content']}\n")

    start_time = time.time()

    response = client.chat.completions.create(
        model=model,
        messages=messages,
        stream=False,
        temperature=0.7,
        max_tokens=512
    )

    elapsed = time.time() - start_time
    content = response.choices[0].message.content
    usage = response.usage

    print(f"Assistant:\n{content}")
    print(f"\n[Non-streaming completed in {elapsed:.2f}s]")
    print(f"[Tokens: prompt={usage.prompt_tokens}, completion={usage.completion_tokens}, total={usage.total_tokens}]")


def main():
    """Main test function."""
    print("\n" + "=" * 60)
    print("Qwen3.5-9B vLLM Test Client")
    print("=" * 60)

    # Create client
    client = create_client()

    # Test model availability
    print("\nChecking model availability...")
    try:
        models = client.models.list()
        available_models = [m.id for m in models.data]
        print(f"Available models: {available_models}")
    except Exception as e:
        print(f"Error listing models: {e}")
        return

    # Run tests
    test_streaming_completion(client)
    test_non_streaming_completion(client)

    # Uncomment below to test multimodal input
    # test_multimodal_input(client)

    print("\n" + "=" * 60)
    print("All tests completed!")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
