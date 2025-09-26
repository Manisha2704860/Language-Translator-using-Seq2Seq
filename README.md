# Language-Translator-using-Seq2Seq
# What i built ?
A simple English-to-French translation system using a sequence-to-sequence neural network with attention, implemented in Keras. It is wrapped in a Flask web server to enable users to input English phrases and get their French translations through a web interface.

# Why i built it ?
To learn and demonstrate how sequence-to-sequence models with attention work for language translation, and to explore integration of deep learning models with web technologies for interactive use.

# How i built it ?
- Created a small dataset of English-French sentence pairs with start/end tokens.

- Built vocabularies mapping words to indices for both languages.

- Created a seq2seq encoder-decoder model with attention using LSTM layers in Keras.

- Trained the model for 30 epochs on the small dataset.

- Created inference models to generate translations word-by-word with start and end tokens.

- Developed a Flask web app with input form, output display, and translation history.

- The app hosts a webpage where users provide English input and see translated French output.

# Installed Libraries :
- numpy

- flask

- tensorflow (which provides keras)

# Installation command :


     pip install numpy flask tensorflow
