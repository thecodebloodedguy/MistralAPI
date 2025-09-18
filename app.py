from llm import MistralModel
from flask import Flask, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

MODEL = MistralModel()

@app.route('/predict', methods=['POST'])
def predict():
    print("Received request")
    data = request.json
    # prompt = data.get('message', '')
    result = MODEL.give_response(data)
    return jsonify({'message': result})

if __name__ == '__main__':
    app.run(debug=True)