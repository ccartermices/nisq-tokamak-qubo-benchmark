"""查询 tianyan176 拓扑，找到一条 4 比特线性链（3 条相邻耦合边）。"""
import config
from collections import defaultdict


def find_linear_chain(edges, length=4):
    """在无向图中找一条长度为 length 的简单路径（线性链）。"""
    adj = defaultdict(set)
    for a, b in edges:
        adj[a].add(b)
        adj[b].add(a)

    def dfs(path, visited):
        if len(path) == length:
            return path
        for nxt in adj[path[-1]]:
            if nxt not in visited:
                visited.add(nxt)
                r = dfs(path + [nxt], visited)
                if r:
                    return r
                visited.remove(nxt)
        return None

    for start in sorted(adj.keys()):
        r = dfs([start], {start})
        if r:
            return r
    return None


def main():
    print("=== 查询 tianyan176 拓扑 ===")
    platform = config.make_platform(config.MACHINE_REAL)
    topo = config.get_machine_topology(platform, config.MACHINE_REAL)
    if topo is None:
        print("[error] 拓扑查询失败")
        return
    available, edges, cfg = topo
    print(f"可用比特数: {len(available)}")
    print(f"可用耦合数: {len(edges)}")
    print(f"前 10 个可用比特: {sorted(available)[:10]}")
    print(f"前 10 条耦合: {sorted(edges)[:10]}")

    chain = find_linear_chain(edges, length=4)
    if chain is None:
        print("[error] 未找到 4 比特线性链")
        return
    print(f"\n=== 选定 4 比特线性链 ===")
    print(f"物理比特: {chain}")
    print(f"耦合: {(chain[0], chain[1])}, {(chain[1], chain[2])}, {(chain[2], chain[3])}")
    # 验证耦合都在 edges 里
    for i in range(3):
        e = tuple(sorted([chain[i], chain[i+1]]))
        print(f"  {e} 在耦合列表中: {e in edges or e[::-1] in edges}")

    # 把链写到文件，方便后续实验读取
    import json
    from pathlib import Path
    out = Path("results/tianyan176_chain.json")
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"chain": chain,
                   "edges_used": [[chain[i], chain[i+1]] for i in range(3)]}, f)
    print(f"\n已写入: {out}")


if __name__ == "__main__":
    main()
