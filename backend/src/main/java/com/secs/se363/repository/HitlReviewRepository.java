package com.secs.se363.repository;

import com.secs.se363.model.HitlReviewEntity;
import java.util.List;
import org.springframework.data.jpa.repository.JpaRepository;
import org.springframework.data.jpa.repository.Query;

public interface HitlReviewRepository extends JpaRepository<HitlReviewEntity, Long> {

    List<HitlReviewEntity> findByPredictionEventEventIdOrderByCreatedAtDesc(String eventId);

    List<HitlReviewEntity> findAllByOrderByCreatedAtDesc();

    @Query("SELECT r.decisionLabel, COUNT(r) FROM HitlReviewEntity r GROUP BY r.decisionLabel")
    List<Object[]> countGroupedByDecisionLabel();
}
