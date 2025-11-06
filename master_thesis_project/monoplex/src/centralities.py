import networkx as nx
import random

def assign_centrality(graph, metric):
    if metric == "degree":
        centrality = dict(graph.out_degree(weight='weight'))
    elif metric == "betweenness":
        centrality = nx.betweenness_centrality(graph, weight='weight')
    elif metric == "page_rank":
        centrality = nx.pagerank(graph, weight='weight')
    elif metric == "random":
        centrality = {node: random.random() for node in graph.nodes()}
    else:
        raise ValueError(f"Unknown centrality metric: {metric}")

    nx.set_node_attributes(graph, centrality, name=metric)
    return graph

def get_nodes(graph, metric, top_k):
    sorted_nodes = sorted(
        graph.nodes(data=True),
        key=lambda x: x[1].get(metric),
        reverse=True
    )
    top_nodes = [node for node, data in sorted_nodes[:top_k]]
    print(len(top_nodes))
    return top_nodes
