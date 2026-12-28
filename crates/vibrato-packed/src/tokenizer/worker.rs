//! Provider of a routine for tokenization.
use std::collections::HashMap;

use crate::common::BOS_EOS_CONNECTION_ID;
use crate::dictionary::connector::{Connector, ConnectorCost, ConnectorWrapper};
use crate::dictionary::mapper::{ConnIdCounter, ConnIdProbs};
use crate::dictionary::word_idx::WordIdx;
use crate::sentence::Sentence;
use crate::token::{Token, TokenIter};
use crate::tokenizer::lattice::{Lattice, Node};
use crate::tokenizer::Tokenizer;

/// Provider of a routine for tokenization.
///
/// It holds the internal data structures used in tokenization,
/// which can be reused to avoid unnecessary memory reallocation.
pub struct Worker<'t> {
    pub(crate) tokenizer: &'t Tokenizer,
    pub(crate) sent: Sentence,
    pub(crate) lattice: Lattice,
    pub(crate) top_nodes: Vec<(usize, Node)>,
    pub(crate) counter: Option<ConnIdCounter>,
    pub(crate) boundary: Option<usize>,
}

impl<'t> Worker<'t> {
    /// Creates a new instance.
    pub(crate) fn new(tokenizer: &'t Tokenizer) -> Self {
        Self {
            tokenizer,
            sent: Sentence::new(),
            lattice: Lattice::default(),
            top_nodes: vec![],
            counter: None,
            boundary: None,
        }
    }

    /// Resets the input sentence to be tokenized.
    pub fn reset_sentence<S>(&mut self, input: S)
    where
        S: AsRef<str>,
    {
        self.sent.clear();
        self.top_nodes.clear();
        self.boundary = None;
        let input = input.as_ref();
        if !input.is_empty() {
            self.sent.set_sentence(input);
            self.sent.compile(self.tokenizer.dictionary().char_prop());
        }
    }

    /// Tokenizes the input sentence set in `state`,
    /// returning the result through `state`.
    pub fn tokenize(&mut self) {
        if self.sent.chars().is_empty() {
            return;
        }
        self.lattice.set_boundary(self.boundary);
        self.tokenizer
            .build_lattice(&self.sent, &mut self.lattice, self.sent.len_char(), &[]);
        self.lattice.append_top_nodes(&mut self.top_nodes);
    }

    #[allow(missing_docs)]
    pub fn tokenize_after(&mut self, context: &str) {
        if context.is_empty() || self.sent.chars().is_empty() {
            return self.tokenize();
        }
        let prefix = self.tokenizer.prefix_nodes(context, &self.sent);
        self.lattice.set_boundary(None);
        self.tokenizer
            .build_lattice(&self.sent, &mut self.lattice, self.sent.len_char(), &prefix);
        self.lattice.append_top_nodes(&mut self.top_nodes);
    }

    #[allow(missing_docs)]
    pub fn set_boundary(&mut self, boundary: Option<usize>) {
        self.boundary = boundary;
    }

    #[allow(missing_docs)]
    pub fn is_connected(&self) -> bool {
        !self.sent.chars().is_empty() && self.lattice.is_connected()
    }

    #[allow(missing_docs)]
    pub fn tokenize_constrained<F>(&mut self, from: usize, goal: u32, steps: F) -> bool
    where
        F: FnMut(usize, usize, WordIdx, u32, &mut Vec<(u32, i32)>),
    {
        if !self.is_connected() {
            return false;
        }
        let path = match self.tokenizer.dictionary().connector() {
            ConnectorWrapper::Matrix(c) => constrained(&self.lattice, c, from, goal, steps),
            ConnectorWrapper::Raw(c) => constrained(&self.lattice, c, from, goal, steps),
            ConnectorWrapper::Dual(c) => constrained(&self.lattice, c, from, goal, steps),
        };
        match path {
            Some(path) => {
                self.top_nodes = path;
                true
            }
            None => false,
        }
    }

    /// Gets the number of resultant tokens.
    #[inline(always)]
    pub fn num_tokens(&self) -> usize {
        self.top_nodes.len()
    }

    /// Gets the `i`-th resultant token.
    #[inline(always)]
    pub fn token<'w>(&'w self, i: usize) -> Token<'w, 't> {
        let index = self.num_tokens() - i - 1;
        Token::new(self, index)
    }

    /// Creates an iterator of resultant tokens.
    #[inline(always)]
    pub const fn token_iter<'w>(&'w self) -> TokenIter<'w, 't> {
        TokenIter::new(self, 0)
    }

    /// Initializes a counter to compute occurrence probabilities of connection ids.
    pub fn init_connid_counter(&mut self) {
        let connector = self.tokenizer.dictionary().connector();
        self.counter = Some(ConnIdCounter::new(
            connector.num_left(),
            connector.num_right(),
        ));
    }

    /// Updates frequencies of connection ids at the last tokenization.
    ///
    /// # Panics
    ///
    /// It will panic when [`Self::init_connid_counter()`] has never been called.
    pub fn update_connid_counts(&mut self) {
        self.lattice
            .add_connid_counts(self.counter.as_mut().unwrap());
    }

    /// Computes the computed occurrence probabilities of connection ids,
    /// returning those for left- and right-ids.
    ///
    /// # Panics
    ///
    /// It will panic when [`Self::init_connid_counter()`] has never been called.
    pub fn compute_connid_probs(&self) -> (ConnIdProbs, ConnIdProbs) {
        self.counter.as_ref().unwrap().compute_probs()
    }
}

struct State {
    end: usize,
    node: usize,
    at: u32,
    cost: i32,
    prev: usize,
}

fn constrained<C, F>(
    lattice: &Lattice,
    connector: &C,
    from: usize,
    goal: u32,
    mut steps: F,
) -> Option<Vec<(usize, Node)>>
where
    C: ConnectorCost,
    F: FnMut(usize, usize, WordIdx, u32, &mut Vec<(u32, i32)>),
{
    let ends = lattice.ends();
    let len = lattice.len_char();
    let mut order: Vec<(usize, usize, usize)> = Vec::new();
    for (end, nodes) in ends.iter().enumerate().skip(1) {
        for (idx, n) in nodes.iter().enumerate() {
            if n.start_word < from && from < end {
                continue;
            }
            order.push((n.start_node, end, idx));
        }
    }
    order.sort_unstable();
    let mut states = Vec::new();
    let mut by_end: Vec<Vec<usize>> = vec![Vec::new(); len + 1];
    for (node, initial) in ends[0].iter().enumerate() {
        by_end[0].push(node);
        states.push(State {
            end: 0,
            node,
            at: 0,
            cost: initial.min_cost,
            prev: usize::MAX,
        });
    }
    let mut best: HashMap<(usize, usize, u32), usize> = HashMap::new();
    let mut reach = Vec::new();
    for &(start, end, idx) in &order {
        let node = &ends[end][idx];
        for k in 0..by_end[start].len() {
            let p = by_end[start][k];
            let (at, cost, pend, pnode) = {
                let s = &states[p];
                (s.at, s.cost, s.end, s.node)
            };
            let left = &ends[pend][pnode];
            let base = cost
                .saturating_add(connector.cost(left.right_id, node.left_id))
                .saturating_add(i32::from(node.word_cost));
            reach.clear();
            if end <= from {
                reach.push((0, 0));
            } else {
                steps(node.start_word, end, node.word_idx(), at, &mut reach);
            }
            for &(next, extra) in &reach {
                if next > goal {
                    continue;
                }
                let cost = base.saturating_add(extra);
                match best.get(&(end, idx, next)) {
                    Some(&s) if states[s].cost <= cost => {}
                    Some(&s) => {
                        states[s].cost = cost;
                        states[s].prev = p;
                    }
                    None => {
                        best.insert((end, idx, next), states.len());
                        by_end[end].push(states.len());
                        states.push(State {
                            end,
                            node: idx,
                            at: next,
                            cost,
                            prev: p,
                        });
                    }
                }
            }
        }
    }
    let (_, last) = by_end[len]
        .iter()
        .copied()
        .filter(|&s| states[s].at == goal)
        .map(|s| {
            let right = ends[len][states[s].node].right_id;
            (
                states[s]
                    .cost
                    .saturating_add(connector.cost(right, BOS_EOS_CONNECTION_ID)),
                s,
            )
        })
        .min_by_key(|&(c, _)| c)?;
    let mut path = Vec::new();
    let mut s = last;
    while states[s].end != 0 {
        let st = &states[s];
        let mut node = ends[st.end][st.node].clone();
        node.min_cost = st.cost;
        path.push((st.end, node));
        s = st.prev;
    }
    Some(path)
}
