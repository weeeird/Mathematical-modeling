import numpy as np
import matplotlib.pyplot as plt

# Define membership functions
def semi_trapezoid_membership(x, a, b, type='left'):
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
    if x <= a or x >= c:
        return 0
    elif a < x <= b:
        return (x - a) / (b - a)
    else:
        return (c - x) / (c - b)

# Membership function parameters
membership_params = {
    'Per Capita Glacier Area': {
        'high': {'a': 22, 'b': 25},  # High
        'mid': {'a': 20, 'b': 22, 'c': 24},  # Medium
        'low': {'a': 20, 'b': 22}  # Low
    },
    'Carbon Emissions/Carbon Footprint': {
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

# Set up the plot
plt.figure(figsize=(18, 12))

# Iterate through each indicator
for i, (indicator, params) in enumerate(membership_params.items()):
    plt.subplot(3, 3, i + 1)  # 3x3 subplot layout

    # Generate x values
    if indicator == 'Carbon Emissions/Carbon Footprint':
        x_values = np.linspace(0, 500000000, 1000)  # Larger range for carbon emissions
    elif indicator == 'Per Capita Road Length':
        x_values = np.linspace(0, 0.015, 1000)  # Smaller range for road length
    elif indicator == 'Seasonal Tourist Concentration Rate':
        x_values = np.linspace(0, 1, 1000)  # Range 0-1 for concentration rate
    else:
        x_values = np.linspace(0, max(params['high']['b'], params['mid']['c'], params['low']['b']) * 1.2, 1000)

    # Calculate membership degrees
    mu_high = [semi_trapezoid_membership(x, params['high']['a'], params['high']['b'], type='right') for x in x_values]
    mu_mid = [triangle_membership(x, params['mid']['a'], params['mid']['b'], params['mid']['c']) for x in x_values]
    mu_low = [semi_trapezoid_membership(x, params['low']['a'], params['low']['b'], type='left') for x in x_values]

    # Plot the membership functions
    plt.plot(x_values, mu_high, label='Good', color='red')
    plt.plot(x_values, mu_mid, label='Mederate', color='green')
    plt.plot(x_values, mu_low, label='Bad', color='blue')

    # Add title and labels
    plt.title(indicator, fontsize=12)
    plt.ylabel('Membership Degree')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)

# Adjust layout
plt.tight_layout()
plt.show()