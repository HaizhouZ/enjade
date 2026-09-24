# Terms

|Term|Meaning|
|---|---|
|per-color DAT|Original divide-and-truncate after each color, including all affected vertices|
|sweep|One ordered traversal of all vertex colors; not a physical timestep|
|latency|Time for one stated operation to complete; GPU and host-completion scopes reported separately|
|fusion|Same numerical update and ordering with fewer kernel boundaries/intermediate global writes|
|candidate|Full geometric DAT candidate; not synonymous with an active AL contact|

|world|Independent scene topology, material data and evolving simulation/contact state|
|substep|One physical integration interval, containing prediction, configured sweeps and velocity completion|
|step|Public runtime call advancing the configured number of substeps; not synonymous with a solver sweep|
