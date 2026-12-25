package com.secs.se363.repository;

import com.secs.se363.model.HitlEnums;
import com.secs.se363.model.PredictionEventEntity;
import java.util.Collection;
import java.util.Optional;
import org.springframework.data.domain.Page;
import org.springframework.data.domain.Pageable;
import org.springframework.data.jpa.repository.JpaRepository;
import org.springframework.data.jpa.repository.Query;
import org.springframework.data.repository.query.Param;

public interface PredictionEventRepository extends JpaRepository<PredictionEventEntity, Long> {

    Optional<PredictionEventEntity> findByEventId(String eventId);

    boolean existsByEventId(String eventId);

    long countByOverallTriageStatusIn(Collection<HitlEnums.TriageStatus> statuses);

    long countByOverallTriageStatus(HitlEnums.TriageStatus status);

    long countByReviewState(HitlEnums.ReviewState reviewState);

    @Query("""
        SELECT e FROM PredictionEventEntity e
        WHERE (:triageStatus IS NULL OR e.overallTriageStatus = :triageStatus)
          AND (:reviewState IS NULL OR e.reviewState = :reviewState)
          AND (:postId IS NULL OR LOWER(e.postId) LIKE LOWER(CONCAT('%', :postId, '%')))
          AND (:queueOnly = false OR e.overallTriageStatus IN (com.secs.se363.model.HitlEnums.TriageStatus.FLAGGED, com.secs.se363.model.HitlEnums.TriageStatus.INDETERMINATE))
        ORDER BY e.processedAt DESC, e.id DESC
    """)
    Page<PredictionEventEntity> searchEvents(
        @Param("triageStatus") HitlEnums.TriageStatus triageStatus,
        @Param("reviewState") HitlEnums.ReviewState reviewState,
        @Param("postId") String postId,
        @Param("queueOnly") boolean queueOnly,
        Pageable pageable
    );
}
