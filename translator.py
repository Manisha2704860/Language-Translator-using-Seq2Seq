import numpy as np
from flask import Flask, request, render_template_string
from keras.models import Model
from keras.layers import Input, LSTM, Embedding, Dense, Attention, Concatenate


# -------------------
# 1. Sample English-French Dataset with start/end tokens
# -------------------
data = [
    ("hello", "<start> bonjour <end>"),
    ("good morning", "<start> bonjour <end>"),
    ("good night", "<start> bonne nuit <end>"),
    ("thank you", "<start> merci <end>"),
    ("i love you", "<start> je t aime <end>"),
    ("see you soon", "<start> à bientôt <end>"),
    ("how are you", "<start> comment allez vous <end>"),
]

eng_texts, fr_texts = zip(*data)

# -------------------
# 2. Build Vocabulary (adds start/end token automatically)
# -------------------
def build_vocab(sentences):
    words = set()
    for s in sentences:
        words.update(s.lower().split())
    word2idx = {w: i + 1 for i, w in enumerate(sorted(words))}
    idx2word = {i: w for w, i in word2idx.items()}
    return word2idx, idx2word

eng_word2idx, eng_idx2word = build_vocab(eng_texts)
fr_word2idx, fr_idx2word = build_vocab(fr_texts)

# Get index of end token to stop decoding
end_token_idx = fr_word2idx.get("<end>")

input_vocab_size = len(eng_word2idx) + 1
target_vocab_size = len(fr_word2idx) + 1

# -------------------
# 3. Convert Sentences to Sequences
# -------------------
def to_seq(sentences, word2idx, max_len=None):
    seqs = []
    for s in sentences:
        seqs.append([word2idx.get(w, 0) for w in s.lower().split()])  # unknown words to 0
    max_len = max_len or max(len(s) for s in seqs)
    padded = np.zeros((len(seqs), max_len), dtype="int32")
    for i, s in enumerate(seqs):
        padded[i, :len(s)] = s
    return padded, max_len

eng_tensor, max_eng_len = to_seq(eng_texts, eng_word2idx)
fr_tensor, max_fr_len = to_seq(fr_texts, fr_word2idx)

# -------------------
# 4. Seq2Seq model with attention
# -------------------
latent_dim = 128

encoder_inputs = Input(shape=(None,))
enc_emb = Embedding(input_vocab_size, latent_dim)(encoder_inputs)
encoder_lstm = LSTM(latent_dim, return_sequences=True, return_state=True)
enc_outputs, state_h, state_c = encoder_lstm(enc_emb)

decoder_inputs = Input(shape=(None,))
dec_emb_layer = Embedding(target_vocab_size, latent_dim)
dec_emb = dec_emb_layer(decoder_inputs)
decoder_lstm = LSTM(latent_dim, return_sequences=True, return_state=True)
dec_outputs, _, _ = decoder_lstm(dec_emb, initial_state=[state_h, state_c])

attn = Attention()
attn_out = attn([dec_outputs, enc_outputs])
concat = Concatenate(axis=-1)([dec_outputs, attn_out])

decoder_dense = Dense(target_vocab_size, activation="softmax")
final_outputs = decoder_dense(concat)

model = Model([encoder_inputs, decoder_inputs], final_outputs)
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy")

# -------------------
# 5. Prepare decoder data (teacher forcing)
# -------------------
decoder_in = fr_tensor[:, :-1]
decoder_out = fr_tensor[:, 1:]

# -------------------
# 6. Train with silent output
# -------------------
print("Training model (this may take some time)...")
model.fit(
    [eng_tensor, decoder_in],
    np.expand_dims(decoder_out, -1),
    epochs=30,
    batch_size=2,
    verbose=0,
)
print("Training completed!")

# -------------------
# 7. Encoder model for inference
# -------------------
encoder_model = Model(encoder_inputs, [enc_outputs, state_h, state_c])

# -------------------
# 8. Decoder model for inference
# -------------------
decoder_state_input_h = Input(shape=(latent_dim,))
decoder_state_input_c = Input(shape=(latent_dim,))
encoder_outputs_input = Input(shape=(None, latent_dim))

decoder_inputs_single = Input(shape=(1,))
dec_emb_single = dec_emb_layer(decoder_inputs_single)

decoder_outputs2, state_h2, state_c2 = decoder_lstm(
    dec_emb_single, initial_state=[decoder_state_input_h, decoder_state_input_c]
)
attn_out2 = attn([decoder_outputs2, encoder_outputs_input])
concat2 = Concatenate(axis=-1)([decoder_outputs2, attn_out2])
decoder_outputs2 = decoder_dense(concat2)

decoder_model = Model(
    [decoder_inputs_single, encoder_outputs_input, decoder_state_input_h, decoder_state_input_c],
    [decoder_outputs2, state_h2, state_c2],
)

# -------------------
# 9. Translation function with start/end token decoding & history
# -------------------
translation_history = []

def translate(sentence):
    seq, _ = to_seq([sentence], eng_word2idx, max_len=max_eng_len)
    enc_outs, h, c = encoder_model.predict(seq)

    target_seq = np.array([[fr_word2idx.get("<start>") or 0]])  # use start token to begin decoding
    decoded = []

    for _ in range(max_fr_len):
        preds, h, c = decoder_model.predict([target_seq, enc_outs, h, c])
        word_id = np.argmax(preds[0, -1, :])
        if word_id == 0 or word_id == end_token_idx:  # stop if zero/padding or end token
            break
        decoded.append(fr_idx2word.get(word_id, ""))
        target_seq = np.array([[word_id]])

    result = " ".join(decoded)
    translation_history.append((sentence, result))
    return result

# -------------------
# 10. Flask webserver
# -------------------
app = Flask(__name__)

HTML_TEMPLATE = """
<!doctype html>
<html>
<head>
    <title>Creative English-French Translator</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 40px; background-color: #f0f9ff; }
        h1 { color: #2c3e50; }
        input[type=text] { width: 60%; padding: 12px; font-size: 18px; }
        button { padding: 12px 24px; font-size: 18px; background-color: #2980b9; color: white; border: none; cursor: pointer; }
        button:hover { background-color: #3498db; }
        .result { margin-top: 20px; font-size: 24px; color: #27ae60; }
        .history { margin-top: 40px; background: white; padding: 20px; border-radius: 8px; max-width: 700px; }
        .history h2 { color: #34495e; }
        .entry { margin-bottom: 10px; }
    </style>
</head>
<body>
    <h1>Creative English to French Translator</h1>
    <form method="post" action="/translate">
        <input type="text" name="input_text" placeholder="Type English phrase here" required autofocus>
        <button type="submit">Translate</button>
    </form>

    {% if translation is not none %}
    <div class="result">🎨 Translation: <strong>{{ translation }}</strong></div>
    {% endif %}

    {% if history %}
    <div class="history">
        <h2>Translation History</h2>
        {% for eng, fr in history %}
        <div class="entry">{{ loop.index }}. "{{ eng }}" → "{{ fr }}"</div>
        {% endfor %}
    </div>
    {% endif %}
</body>
</html>
"""

@app.route("/", methods=["GET"])
def home():
    return render_template_string(HTML_TEMPLATE, translation=None, history=translation_history)

@app.route("/translate", methods=["POST"])
def translate_route():
    sentence = request.form["input_text"]
    translation = translate(sentence)
    return render_template_string(HTML_TEMPLATE, translation=translation, history=translation_history)

if __name__ == "__main__":
    app.run(debug=True)
