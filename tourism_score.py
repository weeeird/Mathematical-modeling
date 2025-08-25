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

# ====================== 3. Example Data ======================
# Actual values of secondary indicators (2020-2022)
secondary_indicator_values = {
    'Glacier Area': [23.53, 23.362937, 23.19706015],
    'Carbon Footprint': [360456420, 367206420, 373704083],
    'Tourism Revenue': [108383883, 119520965, 134631332],
    'Per Capita Income': [48708, 50461, 51146],
    'Urban Economic Benefit': [10, 8, 6],  # %
    'Number of Tourists': [1675000, 1783900, 1925000],
    'Per Capita Road Length': [0.0060212328, 0.0059432575, 0.0058903770],
    'Seasonal Tourist Concentration Rate': [0.45, 0.5, 0.46]
}

# Membership function parameters
membership_params = {
    'Glacier Area': {
        'high': {'a': 22, 'b': 25},  # High
        'mid': {'a': 20, 'b': 22, 'c': 24},  # Medium
        'low': {'a': 20, 'b': 22}  # Low
    },
    'Carbon Footprint': {
        'high': {'a': 350000000, 'b': 400000000},  # High
        'mid': {'a': 300000000, 'b': 350000000, 'c': 400000000},  # Medium
        'low': {'a': 300000000, 'b': 350000000}  # Low
    },
    'Tourism Revenue': {
        'high': {'a': 120000000, 'b': 150000000},  # High
        'mid': {'a': 90000000, 'b': 120000000, 'c': 150000000},  # Medium
        'low': {'a': 90000000, 'b': 120000000}  # Low
    },
    'Per Capita Income': {
        'high': {'a': 50000, 'b': 60000},  # High
        'mid': {'a': 40000, 'b': 50000, 'c': 60000},  # Medium
        'low': {'a': 40000, 'b': 50000}  # Low
    },
    'Urban Economic Benefit': {
        'high': {'a': 8, 'b': 20},  # High
        'mid': {'a': 5, 'b': 8, 'c': 20},  # Medium
        'low': {'a': 5, 'b': 8}  # Low
    },
    'Number of Tourists': {
        'high': {'a': 1800000, 'b': 2000000},  # High
        'mid': {'a': 1500000, 'b': 1800000, 'c': 2000000},  # Medium
        'low': {'a': 1500000, 'b': 1800000}  # Low
    },
    'Per Capita Road Length': {
        'high': {'a': 0.007, 'b': 0.01},  # High
        'mid': {'a': 0.005, 'b': 0.007, 'c': 0.01},  # Medium
        'low': {'a': 0.005, 'b': 0.007}  # Low
    },
    'Seasonal Tourist Concentration Rate': {
        'high': {'a': 0.5, 'b': 0.6},  # High
        'mid': {'a': 0.3, 'b': 0.5, 'c': 0.6},  # Medium
        'low': {'a': 0.3, 'b': 0.5}  # Low
    }
}

# Secondary indicator weights (example)
entropy_weights = np.array([
    0.171521329, 0.170251301, 0.128732871, 0.110153785,
    0.116530328, 0.090001197, 0.09251876, 0.120290073
])

# ====================== 4. Calculate Yearly Scores ======================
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

# ====================== 5. Plot Stacked Bar Chart ======================
# Set up the plot
plt.figure(figsize=(14, 8))

# Year labels
years = ['2020', '2021', '2022']

# Secondary indicator names
indicators = list(secondary_indicator_values.keys())

# Define colors for each indicator
colors = ['#F66F69','#FEB3AE','#FFF4F2', '#1597A5', '#0E606B' ,'#FFC24B', '#90C9E7', '#FA8600']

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