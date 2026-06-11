from ollama_client import ask_ollama

response = ask_ollama("Reply with exactly YES")

print(response)