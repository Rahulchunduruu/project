import re
import google.generativeai as genai
from config import Config
from langchain_core.messages import HumanMessage, AIMessage
from langchain_google_genai import ChatGoogleGenerativeAI


gemini_api_key=Config.GEMINI_API_KEY
genai.configure(api_key=gemini_api_key)

#agent we are booking hotels and buget travelling ex:cheap flights


llm=ChatGoogleGenerativeAI(model='gemini-2.0-flash',
                            google_api_key=gemini_api_key,
                            max_output_tokens=1024,
                            temperature=0.7,
                            timeout=None)

#tool for my agent to get calculation
def calculate(expression):
    try:
        return eval(expression)
    except Exception as e:
        return f"Error in calculation: {str(e)}"


#tool for the agent to get average food items
def average_food_items(name):
    food_ware_house={
        'chicken':'150 grams',
        'mutton':'200 grams',
        'rice':'250 grams',
        'wheat':'300 grams',
        'corn':'400 grams'
    }
    return f"The average food quantity for {name} is {food_ware_house.get(name,'item not found')}."


know_action={
    'calculate':calculate,
    'average_food_items':average_food_items
}

class Agent:
    def __init__(self):
        self.message=[] #message history
    
    def __call__(self,message):
        self.message.append(HumanMessage(content=message))
        response=self.execute()
        self.message.append(AIMessage(content=message))#wht we are taking the input as message the ai generated = response
        return response

    def execute(self):
        response=llm.invoke(self.message)
        return response.content


action_re = re.compile(r'Action:\s*(\w+):\s*(.?)(?:\n|$)', re.MULTILINE)

def run_query(prompt, max_turns=10):
    agent = Agent()   #just a assign a object to agent class
    next_prompt = prompt

    for turn in range(max_turns):
        print(f"Turn {turn+1}:")
        response = agent(next_prompt)
        print(f"Assistant:\n{response}\n")

        actions = action_re.findall(response)

        if actions:
            action, action_input = actions[0]
            action_input = action_input.strip()

            if action not in know_action:
                raise ValueError(f"Unknown action: {action}")

            observation = know_action[action](action_input)
            print(f"Observation: {observation}\n")
            next_prompt = f"Observation: {observation}"
        else:
            if "Answer:" in response:
                print("Final Answer found. Ending interaction.")
                break
            else:
                print("No action found. Ending interaction.")
                break

instruction = """You are a helpful assistant to follow a REACT reasoning pattern.

for each step:
1. Use "Thought:" to think step by step about the problem i am passing to you
2. If you need more information, use "Action : <action_name>: <input>" on a new line
3. After each action, I will provide you an 'Observation:' with the result of the action.
4. Continue thinking and acting until you can provide a final 'Answer:'

Available actions:
- calculate: to perform mathematical calculations. Input should be a valid mathematical expression.
- average_food_items: to get average food items for a given food name. Input should be the name of the food item

Important: Only perform ONE action at a time. then wait for the observation.

Question : I have 2 chickens and 3 muttons. What is the total food quantity I have?
"""

if __name__=="__main__":
    rq = run_query(instruction)
    print("Final Response from Agent:")
    print(rq)