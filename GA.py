import random
from deap import base, creator, tools, algorithms

# 设备数据
equipment_data = {
    "ES": {"C": 15000, "A": 4291667, "M": 5500, "R": 8, "U": 480},
    "SSS": {"C": 85000, "A": 1206667, "M": 1500, "R": 4, "U": 960},
    "PL": {"C": 15000, "A": 1580000, "M": 500, "R": 1.1, "U": 108},
    "MM": {"C": 50000, "A": 633333, "M": 2500, "R": 1.2, "U": 300},
    "OI": {"C": 50000, "A": 1293333, "M": 5000, "R": 0.5, "U": 369},
}

# 目标函数
def evaluate(individual):
    total_cost = 0
    total_availability = 0
    max_resource = 0

    for i, selected in enumerate(individual):
        if selected:  # 如果选择了该设备
            equipment = list(equipment_data.keys())[i]
            C_i = equipment_data[equipment]["C"]
            M_i = equipment_data[equipment]["M"]
            U_i = equipment_data[equipment]["U"]
            A_i = equipment_data[equipment]["A"]
            R_i = equipment_data[equipment]["R"]

            # 计算成本
            total_cost += C_i + (M_i / U_i)
            # 计算可用性
            total_availability += A_i
            # 计算最大资源消耗
            if R_i > max_resource:
                max_resource = R_i

    # 目标1: 最小化成本
    # 目标2: 最大化可用性（取负值）
    # 目标3: 最小化最大资源消耗
    return total_cost, -total_availability, max_resource

# 创建个体和种群
creator.create("FitnessMulti", base.Fitness, weights=(-1.0, 1.0, -1.0))  # 成本最小化，可用性最大化，资源消耗最小化
creator.create("Individual", list, fitness=creator.FitnessMulti)

toolbox = base.Toolbox()

# 定义个体生成函数
toolbox.register("attr_bool", random.randint, 0, 1)  # 0 或 1，表示是否选择该设备
toolbox.register("individual", tools.initRepeat, creator.Individual, toolbox.attr_bool, n=len(equipment_data))
toolbox.register("population", tools.initRepeat, list, toolbox.individual)

# 定义遗传操作
toolbox.register("evaluate", evaluate)
toolbox.register("mate", tools.cxTwoPoint)  # 两点交叉
toolbox.register("mutate", tools.mutFlipBit, indpb=0.1)  # 位翻转变异
toolbox.register("select", tools.selNSGA2)  # NSGA-II 选择

# 参数设置
population_size = 50
generations = 40
crossover_prob = 0.9
mutation_prob = 0.2

# 初始化种群
population = toolbox.population(n=population_size)

# 运行遗传算法
for gen in range(generations):
    offspring = algorithms.varAnd(population, toolbox, cxpb=crossover_prob, mutpb=mutation_prob)
    fits = toolbox.map(toolbox.evaluate, offspring)
    for fit, ind in zip(fits, offspring):
        ind.fitness.values = fit
    population = toolbox.select(offspring + population, k=population_size)

# 提取 Pareto 前沿
pareto_front = tools.sortNondominated(population, len(population), first_front_only=True)[0]

# 输出 Pareto 前沿的解
print("Pareto Front Solutions:")
for idx, ind in enumerate(pareto_front):
    cost, availability, resource = ind.fitness.values
    selected_equipment = [list(equipment_data.keys())[i] for i, val in enumerate(ind) if val]
    print(f"Solution {idx + 1}:")
    print(f"  Selected Equipment: {selected_equipment}")
    print(f"  Total Cost: {round(cost, 2)}")
    print(f"  Total Availability: {round(-availability, 2)}")
    print(f"  Max Resource Consumption: {round(resource, 2)}")
    print()