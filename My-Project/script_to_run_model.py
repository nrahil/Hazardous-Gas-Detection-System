import pickle
import numpy as np
import time

# Load the trained model
with open("model.pkl", "rb") as file:
    model = pickle.load(file)

# Load the scaler
with open("scaler.pkl", "rb") as file:
    scaler = pickle.load(file)

def predict_gas(input_data):
    """Predicts the gas type based on sensor readings."""
    input_scaled = scaler.transform([input_data])  # Scale input
    output = model.predict(input_scaled)
    return output[0]


if __name__ == "__main__":
    print("Prediction service running...")

    while True:
        
        # Example input (You can replace this with actual input handling)
        new_input = [538, 400, 382, 350, 420, 256, 372] 
        result = predict_gas(new_input)
    
    
        #for understanding purpose maped gases to their original values
        # Gas mapping for output interpretation
        # gas_mapping = {0: "NoGas", 1: "Perfume", 2: "Smoke", 3: "Mixture"}
        
        # print(f"Predicted Gas: {gas_mapping.get(result, 'Unknown')}")
        print(f"Predicted Gas: " ,result)
        time.sleep(1)
    
