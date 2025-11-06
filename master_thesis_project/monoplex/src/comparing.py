import pandas as pd
from scipy.stats import kruskal, chi2_contingency, fisher_exact
import json
import numpy as np
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

import utils
import clustering_methods
import ploting
import matplotlib.pyplot as plt

def json_to_array(json):
    max_node_id = max(node for nodes in json.values() for node in nodes)
    labels = [-1] * (max_node_id + 1)

    for cluster_id, nodes in json.items():
        for node in nodes:
            labels[node] = int(cluster_id)

    return labels

### COSPONSORSHIP ###

def build_cluster_df_cosponsorship(labels):
    G = utils.load_graph("cosponsorship")
    records = []

    for index in range(len(labels)):
        node = G.nodes[index]
        
        records.append({
            "le_score": float(node['le_score']),
            "democrat": node['democrat'] == '1',
            "cluster": int(labels[index])
        })

    return pd.DataFrame(records)

def run_stat_tests_cosponsorship(df):
    results = {}

    groups = [df.loc[df['cluster'] == k, 'le_score'] for k in df['cluster'].unique()]
    stat, pval = kruskal(*groups)
    results['le_score'] = {"statistic": stat, "p_value": pval}

    contingency = pd.crosstab(df['democrat'], df['cluster'])
    if contingency.shape == (2, 2):
        _, pval = fisher_exact(contingency)
        results['democrat'] = {"test": "Fisher", "p_value": pval}
    else:
        chi2, pval, dof, _ = chi2_contingency(contingency)
        results['democrat'] = {"test": "Chi-square", "chi2": chi2, "dof": dof, "p_value": pval}

    return results

def values_cosponsorship():
    paths = [
        "monoplex/output/cosponsorship_weighted_10000_2/clusters.json",
        "monoplex/output/cosponsorship_random_10000_2/clusters.json",
        "monoplex/output/cosponsorship_trivalency_10000_2/clusters.json",
        "monoplex/output/cosponsorship_uniform_10000_2/clusters.json"
    ]

    for path in paths:
        json_file = json.load(open(path))
        array = json_to_array(json_file)
        df = build_cluster_df_cosponsorship(array)
        #print(df)
        results = run_stat_tests_cosponsorship(df)
        print("Kruskal–Wallis le_score:")
        print(results['le_score'])

        print("Test democrat:")
        print(results['democrat'])
        print()

    method_results = [
        clustering_methods.spectral_clustering("cosponsorship", k=2),
        clustering_methods.fc_clustering("cosponsorship", k=2),
        clustering_methods.louvain_clustering("cosponsorship"),
        clustering_methods.cp_clustering("cosponsorship")
    ]

    for array in method_results:
        if array is None:
            continue

        df = build_cluster_df_cosponsorship(array)
        #print(df)
        results = run_stat_tests_cosponsorship(df)
        print("Kruskal–Wallis le_score:")
        print(results['le_score'])

        print("Test democrat:")
        print(results['democrat'])
        print()

### TWITCH ###

def build_cluster_df_twitch(labels):
    G = utils.load_graph("twitch")
    records = []

    for index in range(len(labels)):
        node = G.nodes[index]
        
        records.append({
            "views": np.log10(float(node['views'])),
            "partner": node['partner'] == 'True',
            "cluster": int(labels[index])
        })

    return pd.DataFrame(records)

def run_stat_tests_twitch(df):
    results = {}

    groups = [df.loc[df['cluster'] == k, 'views'] for k in df['cluster'].unique()]
    stat, pval = kruskal(*groups)
    results['views'] = {"statistic": stat, "p_value": pval}

    contingency = pd.crosstab(df['partner'], df['cluster'])
    if contingency.shape == (2, 2):
        _, pval = fisher_exact(contingency)
        results['partner'] = {"test": "Fisher", "p_value": pval}
    else:
        chi2, pval, dof, _ = chi2_contingency(contingency)
        results['partner'] = {"test": "Chi-square", "chi2": chi2, "dof": dof, "p_value": pval}

    return results

def values_twitch():
    paths = [
        "monoplex/output/twitch_weighted_10000_2/clusters.json",
        "monoplex/output/twitch_random_10000_2/clusters.json",
        "monoplex/output/twitch_trivalency_10000_2/clusters.json",
        "monoplex/output/twitch_uniform_10000_2/clusters.json"
    ]

    for path in paths:
        json_file = json.load(open(path))
        array = json_to_array(json_file)
        df = build_cluster_df_twitch(array)
        #print(df)
        results = run_stat_tests_twitch(df)
        print("Kruskal–Wallis views:")
        print(results['views'])

        print("Test partner:")
        print(results['partner'])
        print()

    method_results = [
        clustering_methods.spectral_clustering("twitch", k=2),
        clustering_methods.fc_clustering("twitch", k=2),
        clustering_methods.louvain_clustering("twitch"),
        clustering_methods.cp_clustering("twitch")
    ]

    for array in method_results:
        if array is None:
            continue

        df = build_cluster_df_twitch(array)
        #print(df)
        results = run_stat_tests_twitch(df)
        print("Kruskal–Wallis views:")
        print(results['views'])

        print("Test partner:")
        print(results['partner'])
        print()

### GOOGLE SCHOLAR ###

def build_cluster_df_gs(labels):
    G = utils.load_graph("gs")
    records = []

    for index in range(len(labels)):
        node = G.nodes[index]
        
        records.append({
            "citation_count": np.log10(int(node['total_number_of_citations'])),
            "h_index": int(node['h-index']),
            "cluster": int(labels[index])
        })

    return pd.DataFrame(records)

def run_stat_tests_gs(df):
    results = {}

    groups = [df.loc[df['cluster'] == k, 'citation_count'] for k in df['cluster'].unique()]
    stat, pval = kruskal(*groups)
    results['citation_count'] = {"statistic": stat, "p_value": pval}

    groups = [df.loc[df['cluster'] == k, 'h_index'] for k in df['cluster'].unique()]
    stat, pval = kruskal(*groups)
    results['h_index'] = {"statistic": stat, "p_value": pval}

    return results

def values_gs():
    paths = [
        "monoplex/output/gs_weighted_10000_2/clusters.json",
        "monoplex/output/gs_random_10000_2/clusters.json",
        "monoplex/output/gs_trivalency_10000_2/clusters.json",
        "monoplex/output/gs_uniform_10000_2/clusters.json"
    ]

    for path in paths:
        json_file = json.load(open(path))
        array = json_to_array(json_file)
        df = build_cluster_df_gs(array)
        #print(df)
        results = run_stat_tests_gs(df)
        print("Kruskal–Wallis citation_count:")
        print(results['citation_count'])

        print("Kruskal–Wallis h_index:")
        print(results['h_index'])
        print()

    method_results = [
        clustering_methods.spectral_clustering("gs", k=2),
        clustering_methods.fc_clustering("gs", k=2),
        clustering_methods.louvain_clustering("gs"),
        clustering_methods.cp_clustering("gs")
    ]

    for array in method_results:
        if array is None:
            continue

        df = build_cluster_df_gs(array)
        #print(df)
        results = run_stat_tests_gs(df)
        print("Kruskal–Wallis citation_count:")
        print(results['citation_count'])

        print("Kruskal–Wallis h_index:")
        print(results['h_index'])
        print()

### FAST IAC ###

def get_fast_iac_steps(dataset):
    if dataset == "cosponsorship":
        return [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160, 170, 180, 190, 200]
    elif dataset == "twitch":
        return [400, 800, 1200, 1600, 2000, 2400, 2800, 3200, 3600, 4000, 4400, 4800, 5200, 5600, 6000, 6400, 6800]
    elif dataset == "gs":
        return [1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000, 11000, 12000, 13000, 14000]
    else:
        raise ValueError(f"Unknown dataset: {dataset}")
    
def get_normal_running_time(dataset):
    if dataset == "cosponsorship":
        return 0.018
    elif dataset == "twitch":
        return 0.155
    elif dataset == "gs":
        return 0.496
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

def values_fast_iac(dataset):
    normal_values_file = json.load(open(f"monoplex/output/{dataset}_weighted_10000_2/clusters.json"))
    normal_values = json_to_array(normal_values_file)

    ari_values = {}
    array = get_fast_iac_steps(dataset)
    for metrics in ['page_rank', 'degree', 'betweenness', 'random']:
        ari_values[metrics] = []
        for top_k in array:
            fast_values_file = json.load(open(f"monoplex/output/fast/{dataset}_{metrics}_{top_k}/clusters.json"))
            fast_values = json_to_array(fast_values_file)

            ari = adjusted_rand_score(normal_values, fast_values)
            #print(f"{metrics} {top_k} - ARI: {ari}")
            
            ari_values[metrics].append(ari)
    
    ploting.heuristics_results(dataset, ari_values, array)
    ploting.running_time_linechart(dataset, array, normal_running_time=get_normal_running_time(dataset))