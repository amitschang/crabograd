use std::collections::HashSet;

use num_traits::Float;

use crate::backend::Backend;
use crate::value::Value;

/// Build a topological ordering via DFS using pointer identity.
pub(crate) fn topo_sort<T: Float + Send + Sync, B: Backend<T>>(root: &Value<T, B>) -> Vec<Value<T, B>> {
    let mut visited: HashSet<usize> = HashSet::new();
    let mut order: Vec<Value<T, B>> = Vec::new();

    fn dfs<T: Float + Send + Sync, B: Backend<T>>(
        node: &Value<T, B>,
        visited: &mut HashSet<usize>,
        order: &mut Vec<Value<T, B>>,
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
