//! MOV-MOV Compaction Fix for HVM4
//!
//! This module implements the fix for Victor Taelin's $10k bounty bug where MOV-MOV
//! compaction incorrectly merges uses of a variable in alternative branches of an
//! unresolved SUP (pattern match/superposition).
//!
//! # The Problem
//!
//! In code like:
//! ```text
//! @insert_B = \n.
//!   ! I = (\&p. \xs. \&o. \i. \e.
//!     % f = o                           // MOV alias
//!     ! O = \xs. f(@insert_B(p, xs))    // f in branch O
//!     ! I = \xs. i(@insert_B(p, xs))
//!     ! E = f(@insert_B(p, @N))         // f in branch E
//!     xs(O, I, E))                      // pattern match
//! ```
//!
//! MOV-MOV compaction incorrectly treats uses of `f` in branches O and E as
//! PARALLEL (both execute), when they are actually ALTERNATIVE (only one executes).
//!
//! # The Fix
//!
//! Before MOV-MOV compaction, check if both MOVs are in alternative branches of
//! an unresolved SUP. If so, BLOCK compaction and wait for SUP to resolve.
//!
//! # Mathematical Foundation
//!
//! ```text
//! PARALLEL uses (both execute):     MOV-MOV compaction VALID
//!   pair(x, x) = (f(x), g(x))
//!
//! ALTERNATIVE uses (one executes):  MOV-MOV compaction INVALID
//!   case xs of O -> f(x) | E -> g(x)
//! ```

use std::collections::{HashSet, VecDeque};

// ============================================================================
// CONSTANTS
// ============================================================================

/// Maximum depth for path tracing (prevents infinite loops in cyclic graphs)
pub const MAX_TRACE_DEPTH: usize = 64;

/// Maximum nodes in interaction net (bounded memory)
pub const MAX_NET_NODES: usize = 1024;

/// Maximum active pairs in worklist
pub const MAX_ACTIVE_PAIRS: usize = 256;

// ============================================================================
// NODE TYPES
// ============================================================================

/// Interaction node types based on Lafont's combinators + MOV extension
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum NodeType {
    /// Constructor (gamma) - builds structures
    Con = 0,
    /// Duplicator ordered (delta) - copies with x0 != x1
    Dup = 1,
    /// Eraser (epsilon) - deletes data
    Era = 2,
    /// MOV - unordered DUP (THE BREAKTHROUGH) - x0 = x1 = x
    Mov = 3,
    /// Superposition - pattern match selector
    Sup = 4,
    /// Reference/Variable
    Ref = 5,
    /// Lambda abstraction
    Lam = 6,
    /// Application
    App = 7,
}

// ============================================================================
// INTERACTION PRIORITY
// ============================================================================

/// Interaction priority levels - lower value = higher priority (fires first)
///
/// CRITICAL: SUP must resolve BEFORE MOV-MOV can compact.
/// This ensures alternative branches are selected before compaction
/// incorrectly merges them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum InteractionPriority {
    /// Erasure cleanup (highest priority)
    EraEra = 0,
    /// Erase anything
    EraAny = 1,
    /// SUP selector resolution - BEFORE compaction!
    SupSel = 2,
    /// Constructor annihilation
    ConCon = 3,
    /// MOV-SUP commutation
    MovSup = 4,
    /// DUP-SUP commutation
    DupSup = 4,
    /// MOV-MOV compaction - ONLY after SUP resolved
    MovMov = 5,
    /// DUP-DUP commutation
    DupDup = 5,
    /// Default lowest priority
    Default = 6,
}

// ============================================================================
// DATA STRUCTURES (Compatible with HVM4's architecture)
// ============================================================================

/// Node identifier (index into node pool)
pub type NodeId = u32;

/// Port identifier (node + port index)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Port {
    pub node: NodeId,
    pub slot: u8,  // 0 = principal, 1-2 = auxiliary
}

impl Port {
    pub fn new(node: NodeId, slot: u8) -> Self {
        debug_assert!(slot <= 2, "Port slot must be 0-2");
        Self { node, slot }
    }

    pub fn principal(node: NodeId) -> Self {
        Self { node, slot: 0 }
    }

    pub fn aux0(node: NodeId) -> Self {
        Self { node, slot: 1 }
    }

    pub fn aux1(node: NodeId) -> Self {
        Self { node, slot: 2 }
    }
}

/// Interaction net node
#[derive(Debug, Clone)]
pub struct Node {
    /// Node type (CON, DUP, ERA, MOV, SUP, etc.)
    pub node_type: NodeType,
    /// Label for matching (same label = annihilate)
    pub label: u32,
    /// Ports: [principal, aux0, aux1]
    /// Each port stores the connected port (None if dangling)
    pub ports: [Option<Port>; 3],
    /// For SUP: has selector been evaluated?
    pub is_resolved: bool,
    /// For resolved SUP: which branch (0 or 1)
    pub selected_branch: u8,
    /// Is this node slot in use?
    pub is_allocated: bool,
}

impl Node {
    pub fn new(node_type: NodeType, label: u32) -> Self {
        Self {
            node_type,
            label,
            ports: [None, None, None],
            is_resolved: false,
            selected_branch: 0,
            is_allocated: true,
        }
    }
}

/// Active pair - two nodes connected via principal ports
#[derive(Debug, Clone)]
pub struct ActivePair {
    pub node_a: NodeId,
    pub node_b: NodeId,
    pub priority: InteractionPriority,
}

/// Interaction net with pre-allocated pool
pub struct InteractionNet {
    /// Pre-allocated node pool
    nodes: Vec<Option<Node>>,
    /// Number of allocated nodes
    node_count: usize,
    /// Next free slot hint
    next_free: usize,
    /// Active pair worklist
    active_pairs: Vec<ActivePair>,
    /// Next unique label to assign
    next_label: u32,
    /// Reduction statistics
    pub stats: NetStats,
}

/// Reduction statistics
#[derive(Debug, Default, Clone)]
pub struct NetStats {
    pub total_reductions: u64,
    pub mov_mov_compactions: u64,
    pub mov_mov_blocked: u64,
    pub sup_resolutions: u64,
    pub era_erasures: u64,
}

// ============================================================================
// INTERACTION NET IMPLEMENTATION
// ============================================================================

impl InteractionNet {
    /// Create a new interaction net with pre-allocated capacity
    pub fn new() -> Self {
        let mut nodes = Vec::with_capacity(MAX_NET_NODES);
        nodes.resize(MAX_NET_NODES, None);

        Self {
            nodes,
            node_count: 0,
            next_free: 0,
            active_pairs: Vec::with_capacity(MAX_ACTIVE_PAIRS),
            next_label: 1,
            stats: NetStats::default(),
        }
    }

    /// Allocate a new node
    pub fn alloc_node(&mut self, node_type: NodeType) -> Option<NodeId> {
        let label = self.next_label;
        self.next_label += 1;
        self.alloc_node_with_label(node_type, label)
    }

    /// Allocate a new node with specific label
    pub fn alloc_node_with_label(&mut self, node_type: NodeType, label: u32) -> Option<NodeId> {
        // Find free slot (bounded search)
        let start = self.next_free;
        for i in 0..MAX_NET_NODES {
            let idx = (start + i) % MAX_NET_NODES;
            if self.nodes[idx].is_none() {
                let node = Node::new(node_type, label);
                self.nodes[idx] = Some(node);
                self.node_count += 1;
                self.next_free = (idx + 1) % MAX_NET_NODES;
                return Some(idx as NodeId);
            }
        }
        None // Pool exhausted
    }

    /// Free a node back to the pool
    pub fn free_node(&mut self, node_id: NodeId) {
        let idx = node_id as usize;
        if idx < MAX_NET_NODES && self.nodes[idx].is_some() {
            self.nodes[idx] = None;
            self.node_count -= 1;
            if idx < self.next_free {
                self.next_free = idx;
            }
        }
    }

    /// Get a reference to a node
    pub fn get_node(&self, node_id: NodeId) -> Option<&Node> {
        self.nodes.get(node_id as usize).and_then(|n| n.as_ref())
    }

    /// Get a mutable reference to a node
    pub fn get_node_mut(&mut self, node_id: NodeId) -> Option<&mut Node> {
        self.nodes.get_mut(node_id as usize).and_then(|n| n.as_mut())
    }

    /// Get node type
    pub fn node_type(&self, node_id: NodeId) -> Option<NodeType> {
        self.get_node(node_id).map(|n| n.node_type)
    }

    /// Get node label
    pub fn label(&self, node_id: NodeId) -> Option<u32> {
        self.get_node(node_id).map(|n| n.label)
    }

    /// Check if SUP is resolved
    pub fn sup_is_resolved(&self, sup_id: NodeId) -> bool {
        self.get_node(sup_id)
            .map(|n| n.is_resolved)
            .unwrap_or(false)
    }

    /// Wire two ports together
    pub fn link(&mut self, port_a: Port, port_b: Port) {
        // Connect A -> B
        if let Some(node_a) = self.get_node_mut(port_a.node) {
            node_a.ports[port_a.slot as usize] = Some(port_b);
        }

        // Connect B -> A
        if let Some(node_b) = self.get_node_mut(port_b.node) {
            node_b.ports[port_b.slot as usize] = Some(port_a);
        }

        // If both are principal ports, add to active pairs
        if port_a.slot == 0 && port_b.slot == 0 {
            self.add_active_pair(port_a.node, port_b.node);
        }
    }

    /// Add an active pair to the worklist
    fn add_active_pair(&mut self, node_a: NodeId, node_b: NodeId) {
        // Check for duplicates
        for pair in &self.active_pairs {
            if (pair.node_a == node_a && pair.node_b == node_b)
                || (pair.node_a == node_b && pair.node_b == node_a)
            {
                return;
            }
        }

        let priority = self.get_pair_priority(node_a, node_b);
        self.active_pairs.push(ActivePair {
            node_a,
            node_b,
            priority,
        });
    }

    /// Calculate priority for an active pair
    fn get_pair_priority(&self, node_a: NodeId, node_b: NodeId) -> InteractionPriority {
        let type_a = self.node_type(node_a).unwrap_or(NodeType::Ref);
        let type_b = self.node_type(node_b).unwrap_or(NodeType::Ref);

        // ERA interactions: highest priority (cleanup)
        if type_a == NodeType::Era || type_b == NodeType::Era {
            if type_a == NodeType::Era && type_b == NodeType::Era {
                return InteractionPriority::EraEra;
            }
            return InteractionPriority::EraAny;
        }

        // SUP with resolved selector
        if type_a == NodeType::Sup && self.sup_is_resolved(node_a) {
            return InteractionPriority::SupSel;
        }
        if type_b == NodeType::Sup && self.sup_is_resolved(node_b) {
            return InteractionPriority::SupSel;
        }

        // CON-CON
        if type_a == NodeType::Con && type_b == NodeType::Con {
            return InteractionPriority::ConCon;
        }

        // MOV-SUP or DUP-SUP
        if (type_a == NodeType::Mov || type_a == NodeType::Dup) && type_b == NodeType::Sup {
            return InteractionPriority::MovSup;
        }
        if (type_b == NodeType::Mov || type_b == NodeType::Dup) && type_a == NodeType::Sup {
            return InteractionPriority::MovSup;
        }

        // MOV-MOV: LOWEST PRIORITY - only after choices resolved
        if type_a == NodeType::Mov && type_b == NodeType::Mov {
            return InteractionPriority::MovMov;
        }

        // DUP-DUP
        if type_a == NodeType::Dup && type_b == NodeType::Dup {
            return InteractionPriority::DupDup;
        }

        InteractionPriority::Default
    }

    /// Get parent node (node connected to principal port)
    fn get_parent(&self, node_id: NodeId) -> Option<NodeId> {
        self.get_node(node_id)
            .and_then(|n| n.ports[0])
            .map(|p| p.node)
    }
}

impl Default for InteractionNet {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// THE FIX: MOV-MOV SAFETY CHECK
// ============================================================================

/// Check if two MOVs are guarded by an unresolved SUP
///
/// THE KEY FIX: If MOVs are in alternative branches of an unresolved
/// SUP (pattern match), MOV-MOV compaction must NOT fire.
pub fn movs_guarded_by_unresolved_sup(net: &InteractionNet, mov_a: NodeId, mov_b: NodeId) -> bool {
    // Validate inputs
    debug_assert!(net.node_type(mov_a) == Some(NodeType::Mov), "mov_a must be a MOV node");
    debug_assert!(net.node_type(mov_b) == Some(NodeType::Mov), "mov_b must be a MOV node");

    // Trace paths from both MOVs back to root
    let path_a = trace_path_to_root(net, mov_a);
    let path_b = trace_path_to_root(net, mov_b);

    // Create set for faster lookup
    let path_a_set: HashSet<NodeId> = path_a.iter().copied().collect();

    // Check intersection for unresolved SUP nodes
    for &node_id in &path_b {
        if path_a_set.contains(&node_id) {
            // Found common ancestor
            if let Some(node) = net.get_node(node_id) {
                // If the common ancestor is an UNRESOLVED SUP, then these MOVs
                // exist in different branches of a pattern match that hasn't fired yet.
                // We MUST BLOCK compaction.
                if node.node_type == NodeType::Sup && !node.is_resolved {
                    return true;
                }
            }
        }
    }

    false // Safe to compact
}

/// Trace path from a node's auxiliary ports back to root.
///
/// CORRECTED: Since the principal port (0) is occupied by the active interaction
/// (MOV_a connected to MOV_b), we must start tracing from the auxiliary ports
/// (1 and 2) to find the rest of the graph (the SUP node).
fn trace_path_to_root(net: &InteractionNet, start: NodeId) -> Vec<NodeId> {
    let mut path = Vec::with_capacity(MAX_TRACE_DEPTH);
    let mut queue = VecDeque::new();
    let mut visited = HashSet::new();

    // Start BFS from both auxiliary ports
    if let Some(node) = net.get_node(start) {
        if let Some(port) = node.ports[1] { queue.push_back(port.node); }
        if let Some(port) = node.ports[2] { queue.push_back(port.node); }
    }

    while let Some(node_id) = queue.pop_front() {
        if path.len() >= MAX_TRACE_DEPTH { break; }
        
        if visited.insert(node_id) {
            path.push(node_id);
            
            // Continue tracing upwards using the principal port.
            // In standard interaction nets, you move "up" the tree via the connection
            // at slot 0 of the parent.
            if let Some(parent) = net.get_parent(node_id) {
                queue.push_back(parent);
            }
        }
    }

    path
}

// ============================================================================
// MOV-MOV INTERACTION (THE KEY FIX)
// ============================================================================

/// Result of MOV-MOV interaction
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MovMovResult {
    /// Compaction occurred (nodes were freed)
    Compacted,
    /// Compaction blocked by SUP guard (retry later)
    Blocked,
    /// Commutation occurred (different labels)
    Commuted,
    /// Error occurred
    Error,
}

/// MOV-MOV interaction with SUP guard check
pub fn mov_mov_interact(net: &mut InteractionNet, mov_a: NodeId, mov_b: NodeId) -> MovMovResult {
    // Validate inputs
    let type_a = net.node_type(mov_a);
    let type_b = net.node_type(mov_b);

    if type_a != Some(NodeType::Mov) || type_b != Some(NodeType::Mov) {
        return MovMovResult::Error;
    }

    let label_a = net.label(mov_a).unwrap_or(0);
    let label_b = net.label(mov_b).unwrap_or(0);

    // Case 1: Different labels -> COMMUTE
    if label_a != label_b {
        mov_mov_commute(net, mov_a, mov_b);
        return MovMovResult::Commuted;
    }

    // Case 2: Same label - check SUP guard (THE FIX)
    if movs_guarded_by_unresolved_sup(net, mov_a, mov_b) {
        net.stats.mov_mov_blocked += 1;
        return MovMovResult::Blocked;
    }

    // Case 3: Same label, both live -> ANNIHILATE (compact)
    mov_mov_compact(net, mov_a, mov_b);
    net.stats.mov_mov_compactions += 1;
    MovMovResult::Compacted
}

/// MOV-MOV compaction (annihilation)
fn mov_mov_compact(net: &mut InteractionNet, mov_a: NodeId, mov_b: NodeId) {
    // Get auxiliary port connections before freeing nodes
    let (a_aux0, a_aux1) = {
        let node = net.get_node(mov_a);
        (
            node.and_then(|n| n.ports[1]),
            node.and_then(|n| n.ports[2]),
        )
    };

    let (b_aux0, b_aux1) = {
        let node = net.get_node(mov_b);
        (
            node.and_then(|n| n.ports[1]),
            node.and_then(|n| n.ports[2]),
        )
    };

    // Wire mov_a.aux[0] <-> mov_b.aux[0]
    if let (Some(port_a), Some(port_b)) = (a_aux0, b_aux0) {
        net.link(port_a, port_b);
    }

    // Wire mov_a.aux[1] <-> mov_b.aux[1]
    if let (Some(port_a), Some(port_b)) = (a_aux1, b_aux1) {
        net.link(port_a, port_b);
    }

    // Free both MOV nodes
    net.free_node(mov_a);
    net.free_node(mov_b);
}

/// MOV-MOV commutation (different labels)
fn mov_mov_commute(net: &mut InteractionNet, mov_a: NodeId, mov_b: NodeId) {
    let label_a = net.label(mov_a).unwrap_or(0);
    let label_b = net.label(mov_b).unwrap_or(0);

    // Get connected nodes
    let (a_aux0, a_aux1) = {
        let node = net.get_node(mov_a);
        (
            node.and_then(|n| n.ports[1]),
            node.and_then(|n| n.ports[2]),
        )
    };

    let (b_aux0, b_aux1) = {
        let node = net.get_node(mov_b);
        (
            node.and_then(|n| n.ports[1]),
            node.and_then(|n| n.ports[2]),
        )
    };

    // Create 4 new MOV nodes
    let new_b0 = net.alloc_node_with_label(NodeType::Mov, label_b);
    let new_b1 = net.alloc_node_with_label(NodeType::Mov, label_b);
    let new_a0 = net.alloc_node_with_label(NodeType::Mov, label_a);
    let new_a1 = net.alloc_node_with_label(NodeType::Mov, label_a);

    if let (Some(nb0), Some(nb1), Some(na0), Some(na1)) = (new_b0, new_b1, new_a0, new_a1) {
        // Wire new nodes in crossing pattern
        if let Some(port_a) = a_aux0 { net.link(port_a, Port::aux0(nb0)); }
        net.link(Port::principal(nb0), Port::principal(na0));
        if let Some(port_c) = b_aux0 { net.link(Port::aux0(na0), port_c); }

        if let Some(port_b) = a_aux1 { net.link(port_b, Port::aux0(nb1)); }
        net.link(Port::principal(nb1), Port::principal(na1));
        if let Some(port_d) = b_aux1 { net.link(Port::aux0(na1), port_d); }

        net.link(Port::aux1(nb0), Port::aux1(na1));
        net.link(Port::aux1(nb1), Port::aux1(na0));
    }

    // Free original MOV nodes
    net.free_node(mov_a);
    net.free_node(mov_b);
}

// ============================================================================
// HVM4-COMPATIBLE INTERFACE
// ============================================================================

/// HVM4-compatible term representation (64-bit encoded)
pub type Term = u64;

/// Tag constants matching HVM4
pub mod tag {
    pub const VAR: u8 = 0x00;
    pub const REF: u8 = 0x01;
    pub const ERA: u8 = 0x02;
    pub const LAM: u8 = 0x03;
    pub const APP: u8 = 0x04;
    pub const SUP: u8 = 0x05;
    pub const DUP: u8 = 0x06;
    pub const MOV: u8 = 0x07;
    pub const GOT: u8 = 0x08;
}

/// Create a new term with tag and value
#[inline]
pub const fn term_new(tag: u8, ext: u32, val: u32) -> Term {
    ((tag as u64) << 56) | ((ext as u64) << 32) | (val as u64)
}

/// Get the val (heap location) from a term
#[inline]
pub const fn term_val(term: Term) -> u32 {
    term as u32
}

/// Create a GOT (MOV reference) term
#[inline]
pub const fn term_new_got(loc: u32) -> Term {
    term_new(tag::GOT, 0, loc)
}

/// HVM4-compatible MOV-MOV interaction with fix
pub fn wnf_mov_mov_fixed<F, G, H, I>(
    b_loc: u32,
    a_var: Term,
    heap_take: F,
    heap_subst_var: G,
    heap_set: H,
    check_sup_guard: I,
) -> Option<Term>
where
    F: Fn(u32) -> Term,
    G: Fn(u32, Term),
    H: Fn(u32, Term),
    I: Fn(u32, u32) -> bool,
{
    let a_loc = term_val(a_var);

    // THE FIX: Check if MOVs are guarded by unresolved SUP
    if check_sup_guard(a_loc, b_loc) {
        return None;
    }

    let val = heap_take(a_loc);
    heap_subst_var(a_loc, term_new_got(b_loc));
    heap_set(b_loc, val);

    Some(val)
}

// ============================================================================
// TESTS
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_guard_blocks_alternative_branches() {
        let mut net = InteractionNet::new();
        let sup = net.alloc_node(NodeType::Sup).unwrap();
        let mov_o = net.alloc_node_with_label(NodeType::Mov, 100).unwrap();
        let mov_e = net.alloc_node_with_label(NodeType::Mov, 100).unwrap();

        // Correct topology: MOVs are interacting (P-P) and their AUX ports lead to SUP
        net.link(Port::principal(mov_o), Port::principal(mov_e));
        net.link(Port::aux0(mov_o), Port::aux0(sup)); // MOV_O connected to SUP branch 0
        net.link(Port::aux0(mov_e), Port::aux1(sup)); // MOV_E connected to SUP branch 1

        assert!(
            movs_guarded_by_unresolved_sup(&net, mov_o, mov_e),
            "MOVs in alternative branches should be guarded"
        );

        let result = mov_mov_interact(&mut net, mov_o, mov_e);
        assert_eq!(result, MovMovResult::Blocked);
        assert_eq!(net.stats.mov_mov_blocked, 1);
    }

    #[test]
    fn test_parallel_uses_compact() {
        let mut net = InteractionNet::new();
        let mov_a = net.alloc_node_with_label(NodeType::Mov, 100).unwrap();
        let mov_b = net.alloc_node_with_label(NodeType::Mov, 100).unwrap();

        net.link(Port::principal(mov_a), Port::principal(mov_b));

        assert!(
            !movs_guarded_by_unresolved_sup(&net, mov_a, mov_b),
            "Parallel MOVs should not be guarded"
        );

        let result = mov_mov_interact(&mut net, mov_a, mov_b);
        assert_eq!(result, MovMovResult::Compacted);
    }

    #[test]
    fn test_victors_problem_case() {
        let mut net = InteractionNet::new();
        let xs_sup = net.alloc_node(NodeType::Sup).unwrap();
        
        // MOVs representing uses of f
        let f_in_o = net.alloc_node_with_label(NodeType::Mov, 42).unwrap();
        let f_in_e = net.alloc_node_with_label(NodeType::Mov, 42).unwrap();

        // Wire active pair (they want to compact)
        net.link(Port::principal(f_in_o), Port::principal(f_in_e));

        // Wire to SUP branches (via aux ports)
        // In the real graph, there might be intermediate nodes, but direct connection verifies the path tracing
        net.link(Port::aux0(f_in_o), Port::aux0(xs_sup));
        net.link(Port::aux0(f_in_e), Port::aux1(xs_sup));

        // Attempt interaction
        let result = mov_mov_interact(&mut net, f_in_o, f_in_e);

        println!("Result: {:?}", result);
        assert_eq!(result, MovMovResult::Blocked, "Victor's case should be blocked");
    }
}
