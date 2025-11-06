import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm
import matplotlib.pyplot as plt

def plot_kde(path, vectors, value_name):
    for i in range(len(vectors)):
        sns.kdeplot(vectors[i], fill=False, label=f'cluster {i}')

    plt.title(f'{value_name} density')
    plt.xlabel(f'{value_name}')
    plt.legend(frameon=False)   
    plt.savefig(path)
    plt.close()
    
def plot_log10_kde(path, vectors, value_name):
    for i in range(len(vectors)):
        log_vectors = np.log10(vectors[i])
        sns.kdeplot(log_vectors, fill=False, label=f'cluster {i}')

    plt.title(f'{value_name} density')
    plt.xlabel(rf'$\log_{{10}}$({value_name})')
    plt.legend(frameon=False)
    plt.savefig(path)
    plt.close()

### Cosponsorship ###

def plot_cosponsorship_barchart(path, clusters, graph):
    cluster_ids = []
    democrat_ratios = []
    not_democrat_ratios = []

    for cluster, node_ids in clusters.items():
        total_nodes = len(node_ids)
        democrats = sum(graph.nodes[node]['democrat'] == '1' for node in node_ids)
        not_democrats = total_nodes - democrats
        cluster_ids.append(cluster)
        democrat_ratios.append(democrats / total_nodes)
        not_democrat_ratios.append(not_democrats / total_nodes)

    x = np.arange(len(cluster_ids))
    bar_width = 0.8

    fig, ax = plt.subplots()
    ax.bar(x, not_democrat_ratios, bar_width, label='non-democrat', color='steelblue')
    ax.bar(x, democrat_ratios, bar_width, bottom=not_democrat_ratios, label='democrat', color='orchid')

    ax.set_xlabel('Clusters')
    ax.set_ylabel('Probability')
    ax.set_title("Frequency of 'democrat' and 'non-democrat' across clusters")
    ax.set_xticks(x)
    ax.set_xticklabels(cluster_ids)
    ax.legend(loc='upper right')

    plt.savefig(path)
    plt.close()

### Twitch ###

def plot_twitch_barchart(path, clusters, graph):
    cluster_ids = []
    democrat_ratios = []
    not_democrat_ratios = []

    for cluster, node_ids in clusters.items():
        total_nodes = len(node_ids)
        democrats = sum(graph.nodes[node]['partner'] == 'True' for node in node_ids)
        not_democrats = total_nodes - democrats
        cluster_ids.append(cluster)
        democrat_ratios.append(democrats / total_nodes)
        not_democrat_ratios.append(not_democrats / total_nodes)

    x = np.arange(len(cluster_ids))
    bar_width = 0.8

    fig, ax = plt.subplots()
    ax.bar(x, not_democrat_ratios, bar_width, label='non_partner', color='steelblue')
    ax.bar(x, democrat_ratios, bar_width, bottom=not_democrat_ratios, label='partner', color='orchid')

    ax.set_xlabel('Clusters')
    ax.set_ylabel('Probability')
    ax.set_title("Frequency of 'partner' and 'non-partner' across clusters")
    ax.set_xticks(x)
    ax.set_xticklabels(cluster_ids)
    ax.legend(loc='upper right')

    plt.savefig(path)
    plt.close()

def heuristics_results(dataset, ari_values, steps=None):
    colors = {
        'random': '#FF8C00',
        'pagerank': '#00CED1',
        'degree': '#20B2AA',
        'betweenness': '#FF69B4'
    }
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    first_values = list(ari_values.values())[0]
    if steps is None:
        x_values = range(len(first_values))
    else:
        x_values = steps
    
    for heuristic, values in ari_values.items():
        color = colors.get(heuristic, None)
        ax.plot(x_values, values, linewidth=2.5, label=heuristic, color=color)
    
    ax.axhline(y=1.0, color='gray', linestyle='--', linewidth=1.5)
    ax.set_xlabel('Number of Seeds', fontsize=14)
    ax.set_ylabel('Adjusted Rand Index', fontsize=14)

    if dataset == "gs":
        dataset = 'google scholar'
    ax.set_title(f'ARI values for different sets of seed nodes in {dataset.title()} dataset', fontsize=16)
    
    ax.set_ylim(-0.2, 1.2)
    if steps is not None:
        ax.set_xlim(left=min(steps), right=max(steps))
    else:
        ax.set_xlim(left=0, right=len(list(ari_values.values())[0]) - 1)
    
    ax.legend(loc='lower right', fontsize=11, frameon=True)
    ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
    plt.tight_layout()
    
    plt.savefig(f"monoplex/output/fast/graphs/ari_{dataset}.png".replace(" ", "_"))
    plt.close()

def running_time_linechart(dataset, steps, normal_running_time):
    heuristics = ['random', 'page_rank', 'degree', 'betweenness']
    times = {heuristic: [] for heuristic in heuristics}

    for heuristic in heuristics:
        values = []
        for step in steps:
            file = f"monoplex/output/fast/{dataset}_{heuristic}_{step}/report.md"
            with open(file, 'r') as f:
                lines = f.readlines()
                for line in lines:
                    if "Time per simulation:" in line:
                        time_value = float(line.split(" ")[3].strip())
                        values.append(time_value)
                        break
        times[heuristic] = values

    fig, ax = plt.subplots(figsize=(10, 6))
    for heuristic, time_values in times.items():
        ax.plot(steps, time_values, marker='o', label=heuristic)
    
    ax.axhline(y=normal_running_time, color='gray', linestyle='--', linewidth=1.5, label='normal IAC')
    ax.set_xlabel('number of seeds', fontsize=14)
    ax.set_ylabel('time per simulation (s)', fontsize=14)
    ax.legend(loc='lower right', fontsize=11, frameon=True)

    if dataset == "gs":
        dataset = 'google scholar'
        ax.legend(loc='upper right', fontsize=11, frameon=True)

    if dataset == "cosponsorship":
        ax.legend(loc='upper right', fontsize=11, frameon=True)

    ax.set_title(f'Running time comparison for {dataset.title()} dataset', fontsize=16)
    ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
    plt.tight_layout()
    
    plt.savefig(f"monoplex/output/fast/graphs/time_{dataset}.png".replace(" ", "_"))
    plt.close()