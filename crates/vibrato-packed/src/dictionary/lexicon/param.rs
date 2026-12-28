use bincode::{Decode, Encode};

use crate::dictionary::mapper::ConnIdMapper;

#[derive(Debug, Default, Clone, Copy, Eq, PartialEq, Decode, Encode)]
pub struct WordParam {
    pub left_id: u16,
    pub right_id: u16,
    pub word_cost: i16,
}

impl WordParam {
    #[inline(always)]
    pub const fn new(left_id: u16, right_id: u16, word_cost: i16) -> Self {
        Self {
            left_id,
            right_id,
            word_cost,
        }
    }
}

pub enum WordParams {
    Plain(Vec<WordParam>),
    Indexed {
        pairs: Vec<(u16, u16)>,
        rows: Vec<(u16, i16)>,
    },
}

impl<Context> Decode<Context> for WordParams {
    fn decode<D: bincode::de::Decoder<Context = Context>>(
        decoder: &mut D,
    ) -> Result<Self, bincode::error::DecodeError> {
        let params = Vec::<WordParam>::decode(decoder)?;
        Ok(Self::compact(&params).unwrap_or(Self::Plain(params)))
    }
}

bincode::impl_borrow_decode!(WordParams);

impl Encode for WordParams {
    fn encode<E: bincode::enc::Encoder>(
        &self,
        encoder: &mut E,
    ) -> Result<(), bincode::error::EncodeError> {
        self.len().encode(encoder)?;
        for i in 0..self.len() {
            self.get(i).encode(encoder)?;
        }
        Ok(())
    }
}

impl WordParams {
    pub fn new<I>(params: I) -> Self
    where
        I: IntoIterator<Item = WordParam>,
    {
        Self::Plain(params.into_iter().collect())
    }

    fn compact(params: &[WordParam]) -> Option<Self> {
        if params.len() < 4096 {
            return None;
        }
        let mut ids = hashbrown::HashMap::new();
        let mut pairs = Vec::new();
        let mut rows = Vec::with_capacity(params.len());
        for p in params {
            let pair = (p.left_id, p.right_id);
            let id = match ids.entry(pair) {
                hashbrown::hash_map::Entry::Occupied(e) => *e.get(),
                hashbrown::hash_map::Entry::Vacant(e) => {
                    if pairs.len() >= params.len() / 4 {
                        return None;
                    }
                    let id = u16::try_from(pairs.len()).ok()?;
                    pairs.push(pair);
                    e.insert(id);
                    id
                }
            };
            rows.push((id, p.word_cost));
        }
        pairs.shrink_to_fit();
        Some(Self::Indexed { pairs, rows })
    }

    #[inline(always)]
    pub fn get(&self, word_id: usize) -> WordParam {
        match self {
            Self::Plain(params) => params[word_id],
            Self::Indexed { pairs, rows } => {
                let (id, cost) = rows[word_id];
                let (left, right) = pairs[usize::from(id)];
                WordParam::new(left, right, cost)
            }
        }
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        match self {
            Self::Plain(params) => params.len(),
            Self::Indexed { rows, .. } => rows.len(),
        }
    }

    pub fn map_connection_ids(&mut self, mapper: &ConnIdMapper) {
        match self {
            Self::Plain(params) => {
                for p in params {
                    p.left_id = mapper.left(p.left_id);
                    p.right_id = mapper.right(p.right_id);
                }
            }
            Self::Indexed { pairs, .. } => {
                for (left, right) in pairs {
                    *left = mapper.left(*left);
                    *right = mapper.right(*right);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indexed_rows_preserve_the_dictionary_format_and_remapping() {
        let cfg = crate::common::bincode_config();
        let rows: Vec<_> = (0..8192)
            .map(|i| WordParam::new(i % 3, i % 4, (i as i16).wrapping_mul(87)))
            .collect();
        let bytes = bincode::encode_to_vec(&rows, cfg).unwrap();
        let (mut table, n): (WordParams, _) = bincode::decode_from_slice(&bytes, cfg).unwrap();
        assert!(matches!(table, WordParams::Indexed { .. }));
        assert_eq!(bytes.len(), n);
        assert_eq!(bincode::encode_to_vec(&table, cfg).unwrap(), bytes);
        let mut plain = WordParams::new(rows);
        let mapper = ConnIdMapper::new(vec![0, 2, 1], vec![0, 3, 1, 2]);
        plain.map_connection_ids(&mapper);
        table.map_connection_ids(&mapper);
        for i in 0..plain.len() {
            assert_eq!(plain.get(i), table.get(i));
        }
    }

    #[test]
    fn many_distinct_pairs_keep_full_width_ids() {
        let rows: Vec<_> = (0..4096).map(|i| WordParam::new(i, u16::MAX, -1)).collect();
        assert!(WordParams::compact(&rows).is_none());
    }
}
