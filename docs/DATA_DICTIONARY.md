# Data Dictionary

Initial observed source columns:
`user_id`, `stime`, `session_id`, `sequence_id`, `sequence_length`, `event_id`,
`item_id`, `product_id`, `name`, `price`, `c0_name`, `c0_id`, `c1_name`, `c1_id`,
`c2_name`, `c2_id`, `brand_name`, `brand_id`, `item_condition_id`,
`item_condition_name`, `size_name`, `size_id`, `color`, `shipper_id`, `shipper_name`.

Observed event types:
`item_view`, `item_like`, `item_add_to_cart_tap`, `offer_make`, `buy_start`, `buy_comp`.

Observed semantics are provisional until validated across more shards. Record nullability,
cardinality, event mapping, ID semantics and source-version details here as they are verified.
