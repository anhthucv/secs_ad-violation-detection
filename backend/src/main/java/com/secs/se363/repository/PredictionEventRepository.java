package com.secs.se363.repository;

import com.secs.se363.model.HitlEnums;
import com.secs.se363.model.PredictionEventEntity;
import java.util.Collection;
import java.util.Optional;
import org.springframework.data.jpa.repository.JpaRepository;
import org.springframework.data.jpa.repository.JpaSpecificationExecutor;

public interface PredictionEventRepository
    extends JpaRepository<PredictionEventEntity, Long>, JpaSpecificationExecutor<PredictionEventEntity> {

    Optional<PredictionEventEntity> findByEventId(String eventId);

    boolean existsByEventId(String eventId);

    long countByOverallTriageStatusIn(Collection<HitlEnums.TriageStatus> statuses);

    long countByOverallTriageStatus(HitlEnums.TriageStatus status);

    long countByReviewState(HitlEnums.ReviewState reviewState);
}
