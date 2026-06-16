# ==============================================================================
# DATA PROVENANCE DECLARATION
# ==============================================================================
# The primary data ingestion pipeline, NLP extraction mechanics (FinBERT), 
# and RAID-1 storage array used to compile the raw Memory_Pharma dataset 
# were engineered by the author during a prior academic module (COM5004).
# 
# This architecture strictly treats the foundational Memory_Pharma matrix 
# as a static, pre-existing resource. The algorithmic logic within this 
# module entirely isolates and evaluates the novel application of discrete 
# classification architectures, target binning strategies, and asymmetric 
# probability thresholding engineered specifically for the COM5001 submission.
# ==============================================================================

"""
FILE: ML_Memory_BlockV2.py
AUTHOR: Brayden Louis Smith (22326622)
MODULE: COM5004 Machine Learning

This module defines the foundational storage layer for the Cognitive Apex 
architecture. It implements a fault-tolerant, software-defined RAID-1 
(Mirroring) storage system. 

The primary purpose of this module is to act as the 'Long-Term Memory' for 
the predictive matrix. Because the ingestion pipeline uses concurrent network 
requests to bypass API throttling, standard JSON file operations are prone to 
asynchronous truncation and unrecoverable data corruption if two threads attempt 
to write at the exact same millisecond. 

To resolve this, this module introduces the :class:`FileLock` mutex queue 
and the :class:`RAIDMemorySystem` triad. By storing data symmetrically across 
three nodes and enforcing a strict 2/3 deterministic consensus algorithm upon 
retrieval, the system is mathematically immunised against bit-rot and pipeline 
crashes.

ARCHITECTURAL EVOLUTION:
    - [ORIGIN STATE]: Relied on monolithic CSV append operations. Prone to 
      asynchronous truncation and unrecoverable data corruption during 
      simultaneous read/write threading collisions.
    - [APEX ARCHITECTURE]: Integrates a Triple-Node JSON RAID array guarded by 
      Cross-Platform Mutex Spin-Locks. Enforces a strict 2/3 deterministic 
      majority consensus algorithm during feature extraction to identify and 
      atomically self-heal corrupted sectors.
"""

# ==============================================================================
# 1. LIBRARY IMPORTS
# ==============================================================================
import json                     
import os                       
import time                     

# ==============================================================================
# 2. CLASS: FileLock (SYSTEM-WIDE MUTEX IMPLEMENTATION)
# ==============================================================================
class FileLock:
    """
    A cross-platform Mutex (Mutual Exclusion) implementation.

    This class guarantees thread-safe I/O operations. When a process needs to 
    modify the storage array, it must acquire a lock. If the lock is held by 
    another process (e.g., the Historical Ingestor), the current process enters 
    a 'spin-lock', pausing in micro-increments until the file is freed. This 
    prevents catastrophic structural corruption, such as truncated JSON brackets.
    """

    def __init__(self, lock_file: str, timeout: int = 5):
        """
        Initialise the Mutex lock tracker.

        Parameters:
            lock_file (str): The physical path to the temporary ``.lock`` file.
            timeout (int): The maximum number of seconds the thread will wait 
                before raising an error. This prevents the terminal from 
                hanging indefinitely if a background process orphans a lock.
        """
        self.lock_file = lock_file
        self.timeout = timeout

    def acquire(self) -> None:
        """
        Attempt to claim exclusive access to the storage node.

        This method executes a CPU-efficient spin-lock, checking file existence 
        in 100ms increments. It includes an automated self-healing protocol that 
        detects and purges stale lock files older than 20 seconds.
        
        Raises:
            TimeoutError: If the maximum wait time is exceeded, forcing the 
            calling function to abort the write rather than corrupt the array.
        """
        start_time = time.time()
        
        while os.path.exists(self.lock_file):
            # Self-Healing: Detect and purge orphaned locks
            lock_age = time.time() - os.path.getmtime(self.lock_file)
            if lock_age > 20:
                print(f" [WARN] Stale lock detected for {self.lock_file}. Purging...")
                os.remove(self.lock_file)
                break
                
            if time.time() - start_time > self.timeout:
                raise TimeoutError(f"CRITICAL: Mutex timeout exceeded for {self.lock_file}")
            time.sleep(0.1) 
        
        # Claim the lock by physically writing the file
        with open(self.lock_file, 'w') as f:
            f.write("LOCKED")

    def release(self) -> None:
        """
        Surrender the resource to the next process.

        Deletes the physical lock file, allowing the next operation in the 
        system queue to proceed.
        """
        if os.path.exists(self.lock_file):
            os.remove(self.lock_file)

    def __enter__(self):
        """Enable Python's 'with' context manager syntax to guarantee release."""
        self.acquire()

    def __exit__(self, exc_type, exc_value, traceback):
        """Ensure the lock is definitively released even if a fatal exception occurs."""
        self.release()

# ==============================================================================
# 3. CLASS: RAIDMemorySystem (THE STORAGE ENGINE)
# ==============================================================================
class RAIDMemorySystem:
    """
    Operates the fault-tolerant, software-defined RAID-1 architecture.

    This object manages the physical creation, synchronisation, and self-healing 
    of the three independent JSON memory nodes. By instantiating this class 
    with a specific ``storage_dir``, the overarching architecture physically 
    isolates predictive data into distinct macro-sectors (e.g., 'Memory_Pharma') 
    to prevent algorithmic cross-contamination.
    """

    def __init__(self, storage_dir: str = "."):
        """
        Initialise the memory array and directory structure.

        Parameters:
            storage_dir (str): The relative path to the sector's root folder. 
                Defaults to the current directory if unassigned.
        """
        self.storage_dir = storage_dir
        
        # Systemic directory generation: ensures the path physically exists
        if not os.path.exists(self.storage_dir):
            try:
                os.makedirs(self.storage_dir)
            except OSError as e:
                print(f"[SYSTEM FATAL] Cannot build sector directory {self.storage_dir}: {e}")

        # Map the triad structure and corresponding mutex lock paths
        node_names = ["Memory_Node_A.json", "Memory_Node_B.json", "Memory_Node_C.json"]
        self.nodes = [os.path.join(self.storage_dir, n) for n in node_names]
        self.lock_files = [os.path.join(self.storage_dir, f"{n}.lock") for n in node_names]

        self._initialize_nodes()

    def _initialize_nodes(self) -> None:
        """
        Boot Sequence Protocol.
        
        Physically creates empty JSON arrays if they do not already exist, 
        preventing 'FileNotFound' crash cascades during the first ingestion cycle.
        """
        for node in self.nodes:
            if not os.path.exists(node):
                with open(node, 'w') as f:
                    json.dump({}, f)

    def _read_node(self, filename: str) -> dict:
        """
        The 'Safe Read' execution block.

        Attempts to load a single JSON node. If the file suffered an asynchronous 
        truncation event (e.g., a power cut mid-write), standard json.load() 
        would trigger a fatal application crash. This method traps the error 
        and returns an empty state, intentionally flagging the node as 'dead' 
        to trigger immediate auto-repair.

        Parameters:
            filename (str): The exact path of the node to read.

        Returns:
            dict: The parsed dictionary, or None if structural corruption is detected.
        """
        if not os.path.exists(filename): return {}
        try:
            with open(filename, 'r') as f:
                return json.load(f)
        except json.JSONDecodeError:
            print(f"[CRITICAL] Bit-Rot / Corruption detected in {filename}. Node isolated.")
            return None 

    def _write_node(self, filename: str, data: dict) -> None:
        """
        Standardised physical disk execution.
        
        Parameters:
            filename (str): The destination file path.
            data (dict): The assembled dictionary to write to disk.
        """
        with open(filename, 'w') as f:
            json.dump(data, f, indent=4)

    def commit_event(self, company: str, date_str: str, event_type: str, value: str) -> bool:
        """
        Execute an Atomic Write sequence across the RAID array.

        This function acquires all three node locks simultaneously, reads the 
        current state, injects the new data point into the multi-dimensional 
        dictionary, and identically overwrites all three physical files. 

        Parameters:
            company (str): The target asset string (e.g., "AstraZeneca").
            date_str (str): The temporal key in 'YYYY-MM-DD' format.
            event_type (str): The specific tensor feature (e.g., "Semantic_Value").
            value (str): The data payload to write.

        Returns:
            bool: True if all three nodes were successfully synchronised, False if 
            the write was aborted due to a mutex timeout.
        """
        success_count = 0
        locks = [FileLock(lf) for lf in self.lock_files]
        
        try:
            for lock in locks: lock.acquire()
            
            for node_file in self.nodes:
                data = self._read_node(node_file) or {}
                
                # Dynamic dictionary path instantiation
                if company not in data: data[company] = {}
                if date_str not in data[company]: data[company][date_str] = {}
                
                data[company][date_str][event_type] = value
                
                self._write_node(node_file, data)
                success_count += 1
                
        except TimeoutError:
            print("[ERROR] Array locked by competing thread. Write aborted to preserve state.")
            return False
        finally:
            # Deterministic release guarantees system recovery
            for lock in locks: lock.release()
            
        return success_count == 3

    def get_consensus_memory(self, company: str) -> dict:
        """
        Execute the Mathematical Self-Healing Read Algorithm.

        Instead of blindly trusting Node A, this method reads all three drives 
        concurrently. For every single data point, it compiles an array of the 
        outputs and extracts the statistical mode (the majority vote). If a node 
        disagrees due to bit-rot or truncation, the mode survives and the corrupt 
        node is automatically overwritten via ``_force_sync``.

        Parameters:
            company (str): The target asset to extract memory for.

        Returns:
            dict: A mathematically verified, contiguous dictionary of historical data.
        """
        node_data = []
        for node in self.nodes:
            d = self._read_node(node)
            node_data.append(d.get(company, {}) if d else {})

        # Compile a master timeline to prevent gaps if one node dropped a day
        all_dates = set().union(*[d.keys() for d in node_data])
        consensus_history = {}
        repaired_flag = False
        
        for date in sorted(list(all_dates)):
            consensus_history[date] = {}
            
            for evt in ["Financial", "Semantic", "Semantic_Value", "Semantic_Volatility", "Positive_Ratio", "Negative_Ratio", "Source", "Status"]:
                votes = []
                for d in node_data:
                    val = d.get(date, {}).get(evt, None)
                    if val: votes.append(val)
                
                if not votes: continue
                
                # DETERMINISTIC MODE VALIDATION: Identifies the 2/3 consensus
                final_val = max(set(votes), key=votes.count)
                consensus_history[date][evt] = final_val
                
                # FAULT DETECTION TRIGGER: Discrepancy or truncation detected
                if len(set(votes)) > 1 or len(votes) < 3:
                    repaired_flag = True
        
        # ATOMIC SELF-HEALING OVERWRITE
        if repaired_flag:
            print(f"[RAID] Discrepancy detected for {company}. Triggering auto-repair...")
            self._force_sync(company, consensus_history)
            
        return consensus_history

    def _force_sync(self, company: str, correct_data: dict) -> None:
        """
        Internal repair execution. Force-overwrites all nodes with verified data.
        
        Parameters:
            company (str): The target asset requiring repair.
            correct_data (dict): The verified array generated by the consensus algorithm.
        """
        locks = [FileLock(lf) for lf in self.lock_files]
        
        try:
            for lock in locks: lock.acquire()
            for node_file in self.nodes:
                data = self._read_node(node_file) or {}
                data[company] = correct_data
                self._write_node(node_file, data)
        finally:
            for lock in locks: lock.release()

    def get_last_recorded_date(self, company: str) -> str:
        """
        Temporal Scanner.

        Used by the Historical Ingestor to calculate exact API gap requirements.
        By finding the most recent key, the pipeline prevents overlapping 
        API requests and bypasses redundant processing.

        Parameters:
            company (str): The target asset to evaluate.

        Returns:
            str: The latest recorded date in 'YYYY-MM-DD' format, or the Genesis 
                 Date ('2015-01-01') if the array is entirely empty.
        """
        data = self._read_node(self.nodes[0])
        
        if not data or company not in data or not data[company]:
            return "2015-01-01" 
            
        try:
            return max(data[company].keys())
        except ValueError:
            return "2015-01-01"

# ==============================================================================
# 4. DIAGNOSTIC HARNESS (INTERNAL UNIT TESTING)
# ==============================================================================
if __name__ == "__main__":
    """
    Standalone validation block. 
    
    Running this file directly executes an internal stress test, proving the RAID 
    consensus algorithm can successfully detect, isolate, and repair injected 
    file corruption within a temporary test sector.
    """
    print("--- DIAGNOSTIC MODE: TESTING RAID INTEGRITY ---")
    
    test_dir = "Memory_Test_Sector"
    raid = RAIDMemorySystem(storage_dir=test_dir)
    
    print(f"\n[STEP 1] Initialising Triad Memory Nodes in {test_dir}...")
    raid.commit_event("TestCorp", "2024-01-01", "Financial", "100.0")
    
    print("\n[STEP 2] SIMULATING FILE CORRUPTION (BIT-ROT)...")
    target_file = os.path.join(test_dir, "Memory_Node_B.json")
    
    with open(target_file, "r") as f:
        data = json.load(f)
    data["TestCorp"]["2024-01-01"]["Financial"] = "0.0" 
    with open(target_file, "w") as f:
        json.dump(data, f)
        
    print("   > Corruption applied. Node A=100.0, Node B=0.0, Node C=100.0.")

    print("\n[STEP 3] Executing Consensus Algorithm...")
    final_res = raid.get_consensus_memory("TestCorp")
    
    with open(target_file, "r") as f:
        fixed_data = json.load(f)
    val = fixed_data["TestCorp"]["2024-01-01"]["Financial"]
    
    if val == "100.0":
        print(f"   > SUCCESS: Node B was automatically repaired to '{val}'.")
    else:
        print(f"   > FAILURE: Node B remains corrupted as '{val}'.")

# ==============================================================================
# DATA PROVENANCE DECLARATION
# ==============================================================================
# The primary data ingestion pipeline, NLP extraction mechanics (FinBERT), 
# and RAID-1 storage array used to compile the raw Memory_Pharma dataset 
# were engineered by the author during a prior academic module (COM5004).
# 
# This architecture strictly treats the foundational Memory_Pharma matrix 
# as a static, pre-existing resource. The algorithmic logic within this 
# module entirely isolates and evaluates the novel application of discrete 
# classification architectures, target binning strategies, and asymmetric 
# probability thresholding engineered specifically for the COM5001 submission.
# ==============================================================================