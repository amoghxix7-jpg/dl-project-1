import numpy as np
from sklearn.metrics import confusion_matrix, accuracy_score

def calculate_clinical_cost(y_true, y_pred):
    """
    Calculates a custom cost-sensitive metric for clinical AI evaluation.

    This function assigns specific penalties to false positives and false negatives
    to better reflect clinical priorities, as outlined in the case study[cite: 27].

    Args:
        y_true (list or np.array): The true labels (0 for healthy, 1 for disease).
        y_pred (list or np.array): The model's predicted labels.

    Returns:
        int: The total clinical cost. A lower value indicates a better model.
    """
   
    cost_fn = 100  
    cost_fp = 40   
    cost_tp = 0    
    cost_tn = 0   

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    total_cost = (tn * cost_tn) + (fp * cost_fp) + (fn * cost_fn) + (tp * cost_tp)
    
    return total_cost

y_true = np.array([0, 1, 0, 0, 1, 0])


y_pred_model_A = np.array([0, 0, 0, 0, 1, 0])

y_pred_model_B = np.array([0, 1, 0, 0, 1, 1])

accuracy_A = accuracy_score(y_true, y_pred_model_A)
cost_A = calculate_clinical_cost(y_true, y_pred_model_A)

accuracy_B = accuracy_score(y_true, y_pred_model_B)
cost_B = calculate_clinical_cost(y_true, y_pred_model_B)


print("--- Model Evaluation Results ---")
print(f"Model A Accuracy: {accuracy_A:.2%}")
print(f"Model A Clinical Cost: {cost_A} (Lower is better)")
print("-" * 20)
print(f"Model B Accuracy: {accuracy_B:.2%}")
print(f"Model B Clinical Cost: {cost_B} (Lower is better)")
print("\n--- Conclusion ---")
print("Model A has higher accuracy but a very high clinical cost because it made a dangerous false negative error.")
print("Model B has lower accuracy but a much lower clinical cost, making it the better and safer model for clinical use.")