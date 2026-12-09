import ollama

r = ollama.chat(
    model='muse-glimmer:30b',
    messages=[{'role': 'user', 'content': 'Say OK'}],
    options={'temperature': 0.3, 'num_ctx': 2048, 'num_predict': 200},
)
print(r)