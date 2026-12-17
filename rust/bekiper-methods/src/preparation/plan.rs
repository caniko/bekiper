fn augmentation_plan(
    spec: &PreparationSpec,
) -> Result<(
    AugmentedBuilder,
    AugmentedBuilder,
    Option<TrajectoryResampler>,
)> {
    let labels = &spec.labels;
    if labels.is_empty() {
        return Err(BekiperError::Data("pose input has no labels".into()));
    }
    let (mut x_cols, mut y_cols, lik_cols) = label_columns(labels);
    let coord_cols: Vec<String> = x_cols.iter().chain(y_cols.iter()).cloned().collect();

    let mut pre_builder = AugmentedBuilder::new();

    let needs_crop = spec.crop_start_seconds > 0.0
        || spec.crop_end_seconds > 0.0
        || spec.target_trial_length_seconds > 0.0;
    if needs_crop {
        pre_builder = pre_builder.add_step(TemporalCrop {
            crop_start_seconds: spec.crop_start_seconds,
            crop_end_seconds: spec.crop_end_seconds,
            target_length_seconds: spec.target_trial_length_seconds,
            fps: spec.crop_fps,
        });
    }

    pre_builder = pre_builder.add_step(LikelihoodFilter::new(
        spec.likelihood_threshold,
        lik_cols.clone(),
        coord_cols.clone(),
    ));

    if spec.likelihood_trim {
        pre_builder = pre_builder.add_step(LikelihoodTrimmer {
            threshold: spec.likelihood_threshold,
            likelihood_columns: lik_cols.clone(),
        });
    }

    if let Some(arena_shape) = spec.pixel_arena.clone() {
        let reference = bekiper_core::types::CoordinateColumns::new(
            format!("{}_x", labels[0]),
            format!("{}_y", labels[0]),
        );
        pre_builder = pre_builder.add_step(ConfinementNuller {
            perimeter: bekiper_perimeter::perimeter::Perimeter::new("arena", arena_shape),
            reference,
            columns_to_null: coord_cols,
        });
        tracing::debug!("added enclosure confinement nuller");
    }

    if !spec.midpoint_groups.is_empty() {
        pre_builder = pre_builder.add_step(MidpointComputer {
            groups: spec.midpoint_groups.clone(),
        });
        for group in &spec.midpoint_groups {
            x_cols.push(format!("{}_x", group.output_label));
            y_cols.push(format!("{}_y", group.output_label));
        }
    }

    let post = build_post_augment_pipeline(&x_cols, &y_cols, spec);
    let resample = spec.resample_hz.map(|hz| TrajectoryResampler {
        hz,
        max_gap_s: bekiper_pose::steps::resample::DEFAULT_MAX_GAP_S,
        pairs: x_cols.into_iter().zip(y_cols).collect(),
    });
    let post = if resample.is_none() {
        add_directions(post, spec)
    } else {
        post
    };
    Ok((pre_builder, post, resample))
}

fn add_directions(mut post_pipeline: AugmentedBuilder, spec: &PreparationSpec) -> AugmentedBuilder {
    if let Some(step) = &spec.snout_direction {
        post_pipeline = post_pipeline.add_step(step.clone());
    }
    if spec.ear_directions {
        post_pipeline = post_pipeline.add_step(EarDirectionStep);
    }
    post_pipeline
}

/// Column lists are derived once from the source label order.
fn label_columns(labels: &[String]) -> (Vec<String>, Vec<String>, Vec<String>) {
    let x = labels.iter().map(|l| format!("{l}_x")).collect();
    let y = labels.iter().map(|l| format!("{l}_y")).collect();
    let likelihood = labels.iter().map(|l| format!("{l}_likelihood")).collect();
    (x, y, likelihood)
}

/// Extract the arena perimeter as an `ObjectShape` for confinement nulling.
/// Returns `None` if no perimeter labeled "arena" exists.
pub fn find_arena_shape(
    perimeters: &[PerimeterSpec],
) -> Option<bekiper_perimeter::object_shape::ObjectShape> {
    use bekiper_perimeter::circle::Circle;
    use bekiper_perimeter::object_shape::ObjectShape;
    use bekiper_perimeter::polygon::Polygon;
    use bekiper_perimeter::rectangle::Rectangle;
    use bekiper_perimeter::triangle::Triangle;

    perimeters.iter().find_map(|spec| match spec {
        PerimeterSpec::Circle {
            label,
            center_x,
            center_y,
            radius,
        } if label == "arena" => Some(ObjectShape::Circle(Circle::new(
            *center_x, *center_y, *radius,
        ))),
        PerimeterSpec::Rectangle {
            label,
            center_x,
            center_y,
            width,
            height,
        } if label == "arena" => Some(ObjectShape::Rectangle(Rectangle::new(
            *center_x, *center_y, *width, *height,
        ))),
        PerimeterSpec::Polygon { label, vertices } if label == "arena" => {
            Some(ObjectShape::Polygon(Polygon::new(vertices.clone())))
        }
        PerimeterSpec::Triangle { label, vertices } if label == "arena" => Some(
            ObjectShape::Triangle(Triangle::new(vertices[0], vertices[1], vertices[2])),
        ),
        _ => None,
    })
}
