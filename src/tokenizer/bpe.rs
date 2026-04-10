use anyhow::Result;
use lazy_static::lazy_static;
use tiktoken_rs::CoreBPE;
use tiktoken_rs::r50k_base;

pub trait ITokenizer {
    fn encode(&self, text: &str) -> Vec<u32>;
    fn decode(&self, ids: &[u32]) -> Result<String>;
}

pub struct BpeTokenizer {
    bpe: CoreBPE,
}

impl BpeTokenizer {
    pub fn new() -> Self {
        Self {
            bpe: r50k_base().unwrap(),
        }
    }
}

impl ITokenizer for BpeTokenizer {
    fn encode(&self, text: &str) -> Vec<u32> {
        self.bpe.encode_with_special_tokens(text)
    }

    fn decode(&self, ids: &[u32]) -> Result<String> {
        self.bpe.decode(&Vec::from(ids))
    }
}

lazy_static! {
    pub static ref TOKENIZER: BpeTokenizer = BpeTokenizer::new();
}

/*
pub fn text_to_token_ids<B: Backend>(
    text: &str,
    tokenizer: &tokenizer::BpeTokenizer,
) -> Tensor<B, 2, Int> {
    let encoded = tokenizer.encode(text);
    Tensor::<B, 1, Int>::from(&encoded[..]).unsqueeze()
}

pub fn token_ids_to_text<B: Backend>(
    token_ids: Tensor<B, 2, Int>,
    tokenizer: &tokenizer::BpeTokenizer,
) -> Result<String> {
    let out_ids = token_ids.squeeze::<1>(0).to_data();
    let u32_ids = if let Ok(i32_ids) = out_ids.to_vec::<i32>() {
        i32_ids.iter().map(|id| *id as u32).collect::<Vec<_>>()
    } else {
        let i64_ids = out_ids.to_vec::<i64>().unwrap();
        i64_ids.iter().map(|id| *id as u32).collect::<Vec<_>>()
    };
    tokenizer.decode(&u32_ids)
}
*/
