(define (problem uav-mission-problem)
  (:domain uav-mission)
  (:objects
    uav1 - uav
    home - location
    loc_t1 loc_t2 - location
    t1 t2 - target
  )
  (:init
    (at uav1 home)
    (home home)
    (target-at t1 loc_t1)
    (target-at t2 loc_t2)
  )
  (:goal
    (and
      (visited t1)
      (visited t2)
      (at uav1 home)
    )
  )
)
