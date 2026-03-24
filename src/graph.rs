use std::collections::HashSet;

use num_traits::Float;

use crate::value::Value;

/// Build a topological ordering via DFS using pointer identity.
pub(crate) fn topo_sort<T: Float + Send + Sync>(root: &Value<T>) -> Vec<Value<T>> {
    let mut visited: HashSet<usize> = HashSet::new();
    let mut order: Vec<Value<T>> = Vec::new();

    fn dfs<T: Float + Send + Sync>(
        node: &Value<T>,
        visited: &mut HashSet<usize>,
        order: &mut Vec<Value<T>>,
    ) {
        let id = node.ptr() as usize;
        if visited.contains(&id) {
            return;
        }
        visited.insert(id);
        let children = node.lock_inner().children.clone();
        for child in &children {
            dfs(child, visited, order);
        }
        order.push(node.clone());
    }

    dfs(root, &mut visited, &mut order);
    order
}
