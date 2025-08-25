import numpy as np
import matplotlib.pyplot as plt

# ====================== 1. Define Membership Functions ======================
def semi_trapezoid_membership(x, a, b, type='left'):
    """
    Semi-trapezoidal membership function
    :param x: Indicator value
    :param a: Parameter a
    :param b: Parameter b
    :param type: Type, 'left' or 'right'
    :return: Membership degree
    """
    if type == 'left':
        if x <= a:
            return 1
        elif a < x < b:
            return (b - x) / (b - a)
        else:
            return 0
    elif type == 'right':
        if x <= a:
            return 0
        elif a < x < b:
            return (x - a) / (b - a)
        else:
            return 1
    else:
        raise ValueError("Type must be 'left' or 'right'")

def triangle_membership(x, a, b, c):
    """
    Triangular membership function
    :param x: Indicator value
    :param a: Left boundary
    :param b: Vertex
    :param c: Right boundary
    :return: Membership degree
    """
    if x <= a or x >= c:
        return 0
    elif a < x <= b:
        return (x - a) / (b - a)
    else:
        return (c - x) / (c - b)

# ====================== 2. Define Evaluation Levels ======================
def evaluate_level(x, params):
    """
    Calculate membership degrees for three levels (High, Medium, Low)
    :param x: Indicator value
    :param params: Membership function parameters
    :return: Membership degrees (High, Medium, Low)
    """
    mu_high = semi_trapezoid_membership(x, params['high']['a'], params['high']['b'], type='right')
    mu_mid = triangle_membership(x, params['mid']['a'], params['mid']['b'], params['mid']['c'])
    mu_low = semi_trapezoid_membership(x, params['low']['a'], params['low']['b'], type='left')
    return mu_high, mu_mid, mu_low

# ====================== 3. Entropy Weight Method ======================
def entropy_weight(data):
    """
    Calculate weights using the entropy weight method
    :param data: 2D array of indicator values (rows: years, columns: indicators)
    :return: Weights for each indicator
    """
    # Normalize the data
    normalized_data = data / np.sum(data, axis=0)
    # Calculate entropy
    k = 1 / np.log(data.shape[0])
    entropy = -k * np.sum(normalized_data * np.log(normalized_data + 1e-10), axis=0)
    # Calculate weights
    weights = (1 - entropy) / np.sum(1 - entropy)
    return weights

# ====================== 4. Example Data ======================
# Actual values of secondary indicators (2020-2022)
secondary_indicator_values = {
    'Forest Cover': [35.00, 34.00, 33.61],  # %
    'Carbon Footprint': [1204324, 1258398, 1499581],  # Metric tons
    'Tourism Revenue': [1, 4, 5],  # 亿 (100 million)
    'Per Capita Income': [55493, 59684, 623905],  # 元
    'Number of Tourists': [449285, 859233, 1432989],  # Number of tourists
    'Seasonal Tourist Concentration Rate': [0.65, 0.56, 0.61]  # Ratio
}

# Membership function parameters
membership_params = {
    'Forest Cover': {
        'high': {'a': 35, 'b': 40},  # High
        'mid': {'a': 30, 'b': 35, 'c': 40},  # Medium
        'low': {'a': 30, 'b': 35}  # Low
    },
    'Carbon Footprint': {
        'high': {'a': 1200000, 'b': 1500000},  # High
        'mid': {'a': 1000000, 'b': 1200000, 'c': 1500000},  # Medium
        'low': {'a': 1000000, 'b': 1200000}  # Low
    },
    'Tourism Revenue': {
        'high': {'a': 4, 'b': 6},  # High
        'mid': {'a': 2, 'b': 4, 'c': 6},  # Medium
        'low': {'a': 2, 'b': 4}  # Low
    },
    'Per Capita Income': {
        'high': {'a': 60000, 'b': 70000},  # High
        'mid': {'a': 50000, 'b': 60000, 'c': 70000},  # Medium
        'low': {'a': 50000, 'b': 60000}  # Low
    },
    'Number of Tourists': {
        'high': {'a': 1000000, 'b': 1500000},  # High
        'mid': {'a': 500000, 'b': 1000000, 'c': 1500000},  # Medium
        'low': {'a': 500000, 'b': 1000000}  # Low
    },
    'Seasonal Tourist Concentration Rate': {
        'high': {'a': 0.6, 'b': 0.7},  # High
        'mid': {'a': 0.5, 'b': 0.6, 'c': 0.7},  # Medium
        'low': {'a': 0.5, 'b': 0.6}  # Low
    }
}

# Convert data to 2D array for entropy weight calculation
data_matrix = np.array(list(secondary_indicator_values.values())).T

# Calculate weights using entropy weight method
entropy_weights = entropy_weight(data_matrix)

# ====================== 5. Calculate Yearly Scores ======================
# Initialize yearly scores and contributions
yearly_scores = []
yearly_indicator_contributions = []  # Store contributions of each secondary indicator

# Iterate through each year (2020, 2021, 2022)
for year_idx in range(3):  # 3 years
    total_score = 0  # Total score for the current year
    indicator_contributions = []  # Contributions of each indicator for the current year

    # Iterate through each indicator
    for i, (indicator, values) in enumerate(secondary_indicator_values.items()):
        # Get the indicator value for the current year
        value = values[year_idx]
        # Get membership function parameters
        params = membership_params[indicator]
        # Calculate membership degrees for High, Medium, Low
        mu_high, mu_mid, mu_low = evaluate_level(value, params)
        # Get the weight of the secondary indicator
        weight = entropy_weights[i]
        # Calculate the weighted score for the current indicator
        indicator_score = (mu_low * 1 + mu_mid * 2 + mu_high * 3) * weight
        # Add to the total score
        total_score += indicator_score
        # Store the contribution of the current indicator
        indicator_contributions.append(indicator_score)

    # Store the total score and indicator contributions for the current year
    yearly_scores.append(total_score)
    yearly_indicator_contributions.append(indicator_contributions)

# ====================== 6. Plot Stacked Bar Chart ======================
# Set up the plot
plt.figure(figsize=(14, 8))

# Year labels
years = ['2020', '2021', '2022']

# Secondary indicator names
indicators = list(secondary_indicator_values.keys())

# Define colors for each indicator
colors = [
    '#d16ba5', '#c777b9', '#ba83ca', '#aa8fd8',
    '#9a9ae1', '#8aa7ec', '#79b3f4', '#69bff8'
]

# Plot stacked bar chart
bottom = np.zeros(len(years))  # Initialize bottom to 0
for i, indicator in enumerate(indicators):
    contributions = [yearly_indicator_contributions[year_idx][i] for year_idx in range(3)]
    plt.bar(years, contributions, label=indicator, bottom=bottom, color=colors[i])
    bottom += np.array(contributions)

# Add title and labels
plt.title('Yearly Scores (2020-2022)', fontsize=16)
plt.xlabel('Year', fontsize=12)
plt.ylabel('Score', fontsize=12)
plt.legend(loc='upper left', bbox_to_anchor=(1, 1), prop={'size': 12})  # Place legend on the right

# Show the plot
plt.tight_layout()
plt.show()

# Print yearly scores
for year_idx, score in enumerate(yearly_scores):
    print(f"{2020 + year_idx} Year Total Score: {score:.4f}")