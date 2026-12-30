//! Scaled dot-product attention: each query's softmax-weighted values over the keys it sees, by how
//! a launch keeps those keys.

pub use crate::kernels::attention::{Flash, Strategy};
pub(crate) use crate::kernels::attention::{Heads, Rows, Scale};

pub mod flash {
    pub use crate::kernels::attention::flash::{
        Duo, Head, HeadPairs, KeyCount, Queries, Rows, Scattered, Span, Tokens, Visible,
    };

    pub(crate) mod one {
        pub(crate) use crate::kernels::attention::flash::one::scaled_dot_product_attention;
    }

    pub(crate) mod single_pass {
        pub(crate) use crate::kernels::attention::flash::single_pass::{
            Visibility, scaled_dot_product_attention,
        };
    }
}

pub mod full {
    pub use crate::kernels::attention::full::{Joint, linear_joint};
    pub(crate) use crate::kernels::attention::full::{Text, copy_tokens};

    pub mod head {
        pub use crate::kernels::attention::full::head::Replicated;
        pub(crate) use crate::kernels::attention::full::head::Scale;
    }

    pub(crate) mod heads {
        pub(crate) use crate::kernels::attention::full::heads::{rms_norm, rms_norm_live};

        pub(crate) mod tiles {
            pub(crate) use crate::kernels::attention::full::heads::tiles::{
                Major, rms_norm, rms_norm_unweighted,
            };
        }
    }

    pub mod paged {
        pub use crate::kernels::attention::full::paged::{
            Cache, Context, Items, ItemsShape, LayerPool, Packing, ReachRows, Retained, Tiling,
            Waves, WideTime128, Work,
        };
        pub(crate) use crate::kernels::attention::full::paged::{
            Records, Rows, scaled_dot_product_attention, scaled_dot_product_attention_retained,
        };

        pub mod causal {
            pub use crate::kernels::attention::full::paged::causal::CausalChunkPages;
        }

        pub mod chunks {
            pub use crate::kernels::attention::full::paged::chunks::{Cache, Masks, Packing};
        }

        pub mod gqa {

            pub mod items {
                pub use crate::kernels::attention::full::paged::gqa::items::{Items, Shape};
                pub(crate) use crate::kernels::attention::full::paged::gqa::items::{
                    scaled_dot_product_attention, scaled_dot_product_attention_heads,
                };
            }
        }
    }
}

pub mod geometry {
    pub use crate::kernels::attention::geometry::{
        Head, Heads, Hidden, KvWidth, QueryGroups, QueryHeads, QueryWidth, Rotated, Vocabulary,
        Windows, scale,
    };
}

pub mod gqa {
    pub use crate::kernels::attention::gqa::{Attended, Cache, History, Paged, Read};
    pub(crate) use crate::kernels::attention::gqa::{Source, scaled_dot_product_attention};

    pub mod causal {
        pub use crate::kernels::attention::gqa::causal::{DiagonalMask, diagonal_mask};
        pub(crate) use crate::kernels::attention::gqa::causal::{KvRows, QueryRows, Shards};
    }

    pub mod paged {
        pub use crate::kernels::attention::gqa::paged::{Pages, Read};
        pub(crate) use crate::kernels::attention::gqa::paged::{
            Query, scaled_dot_product_attention,
        };
    }
}

pub mod latent {
    pub(crate) use crate::kernels::attention::latent::Rows;
    pub use crate::kernels::attention::latent::{
        Bias, Combined, History, LatentKeyValue, ProjectionWidth, Query, Slot, Table,
    };
}

pub mod single {
    pub use crate::kernels::attention::single::{
        Head, Major, Quad, Rotation, Rows, Tokens, TokensView, Trips, Visible,
    };
}

pub mod table {
    pub(crate) use crate::kernels::attention::table::{Access, Length, Offsets};
    pub use crate::kernels::attention::table::{
        BlockIndex, FIELDS, KeyValue, Offset, PADDING_BIAS, Read, Selection, byte_offset,
        byte_offsets,
    };
}
