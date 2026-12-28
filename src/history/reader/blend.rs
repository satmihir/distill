use crate::history::Scored;

// Judge rank carries more evidence, but hybrid rank remains an independent signal.
const JUDGE_WEIGHT: f64 = 3.0;
const HYBRID_WEIGHT: f64 = 1.0;
const RANK_OFFSET: f64 = 60.0;

pub(super) fn apply(ranked: &mut [Scored], scores: &[f32]) {
    let mut judge_order: Vec<usize> = (0..ranked.len()).collect();
    judge_order.sort_by(|&a, &b| scores[b].partial_cmp(&scores[a]).unwrap().then(a.cmp(&b)));
    let mut judge_rank = vec![0; ranked.len()];
    for (rank, &index) in judge_order.iter().enumerate() {
        judge_rank[index] = rank;
    }
    let mut order: Vec<usize> = (0..ranked.len()).collect();
    let fused = |i: usize| {
        JUDGE_WEIGHT / (RANK_OFFSET + judge_rank[i] as f64 + 1.0)
            + HYBRID_WEIGHT / (RANK_OFFSET + i as f64 + 1.0)
    };
    order.sort_by(|&a, &b| fused(b).total_cmp(&fused(a)).then(a.cmp(&b)));
    let old = ranked.to_vec();
    for (position, &index) in order.iter().enumerate() {
        ranked[position] = old[index];
        ranked[position].score = old[position].score;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equal_judge_scores_keep_incoming_order() {
        let mut ranked: Vec<_> = (0..4)
            .map(|i| Scored {
                row: i,
                passage: 0,
                score: 1.0,
            })
            .collect();
        apply(&mut ranked, &[1.0; 4]);
        assert_eq!(
            ranked.iter().map(|c| c.row).collect::<Vec<_>>(),
            vec![0, 1, 2, 3]
        );
    }
}
