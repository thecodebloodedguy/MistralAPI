# Use a pipeline as a high-level helper
from transformers import pipeline
from transformers import pipeline


class MistralModel:
    def __init__(self):
        """
        Initialize the MistralModel class, setting up the text generation pipeline.
        """
        self.pipe = pipeline("text-generation", model="mistralai/Mistral-7B-Instruct-v0.2")

    def give_response(self, query):
        """
        Function to generate a response to a given query using the Mistral model.
        
        Args:
            query (str): The input query for which a response is needed.
            
        Returns:
            str: The generated response text.
        """
        # messages = [
        # {"role": "system", "content": "You are a well educated assistant from Dogra region in Jammu!"},
        # {"role": "user", "content": f"{query}"},
        # ]
        response = self.pipe(query)
        return response[0]['generated_text'][-1]['content']