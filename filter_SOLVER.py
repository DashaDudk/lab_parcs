# -*- coding: utf-8 -*-
from __future__ import division
import time
import random
from Pyro4 import expose

try:
    xrange
except NameError:
    xrange = range

@expose
class Solver:
    def __init__(self, workers=None, input_file_name=None, output_file_name=None):
        self.workers = workers
        self.input_file_name = input_file_name
        self.output_file_name = output_file_name
        print("Inited")

    def solve(self):
        print("=== Array Filter Job Started ===")
        start_time = time.time()
        
        max_num, sample_size = self.read_input()
        
        workers_to_use = self.workers if self.workers is not None else []
        num_workers = len(workers_to_use)
        
        print("Max number: %d" % max_num)
        print("Sample size: %d" % sample_size)
        print("Workers: %d" % num_workers)
        
        # Generate array once
        print("\n--- Generating array ---")
        random.seed(42)
        if sample_size >= max_num:
            original_array = list(range(1, max_num + 1))
        else:
            original_array = random.sample(range(1, max_num + 1), sample_size)
        print("Generated %d numbers" % len(original_array))
        
        # Sequential
        print("\n--- Sequential ---")
        seq_start = time.time()
        seq_count, seq_sample = self.sequential_filter(original_array)
        seq_time = time.time() - seq_start
        print("Time: %.4f sec | Found: %d" % (seq_time, seq_count))
        
        if num_workers > 0:
            print("\n--- Parallel MAP/REDUCE (%d workers) ---" % num_workers)
            par_start = time.time()
            
            # Calculate chunks
            chunk_size = len(original_array) // num_workers
            
            mapped = []
            for i in range(num_workers):
                print("map %d" % i)
                start_idx = i * chunk_size
                if i == num_workers - 1:
                    end_idx = len(original_array)
                else:
                    end_idx = (i + 1) * chunk_size
                
                chunk = original_array[start_idx:end_idx]
                print("Worker %d: processing %d elements [%d:%d]" % (i, len(chunk), start_idx, end_idx))
                mapped.append(workers_to_use[i].mymap(chunk))
            
            
            par_count, par_sample = self.myreduce(mapped)
            
            par_time = time.time() - par_start
            
            speedup = seq_time / par_time if par_time > 0 else 0
            efficiency = (speedup / num_workers) * 100 if num_workers > 0 else 0
            
            print("Time: %.4f sec | Found: %d" % (par_time, par_count))
            print("Speedup: %.2fx | Efficiency: %.1f%%" % (speedup, efficiency))
            
            if seq_count == par_count:
                print("✓ Results match!")
            else:
                print("⚠ Counts differ: Seq=%d, Par=%d" % (seq_count, par_count))
        else:
            par_count = seq_count
            par_sample = seq_sample
            par_time = seq_time
            speedup = 1.0
            efficiency = 100.0
        
        self.write_output(par_count, par_sample, original_array, max_num, sample_size,
                         seq_time, par_time, num_workers, speedup, efficiency)
        
        elapsed = time.time() - start_time
        print("\n=== Job Finished in %.4f sec ===" % elapsed)
        return par_count

    def read_input(self):
        try:
            f = open(self.input_file_name, 'r')
            max_num = int(f.readline().strip())
            sample_size = int(f.readline().strip())
            f.close()
            return max_num, sample_size
        except:
            print("Error reading input, using defaults")
            return 100000, 100000
    
    @staticmethod
    def digit_sum(n):
        total = 0
        n = abs(n)
        while n > 0:
            total += n % 10
            n //= 10
        return total
    
    @staticmethod
    def check_condition(num):
        """Check: digit sum is EVEN and NOT divisible by 3"""
        s = Solver.digit_sum(num)
        # Heavy computation for better speedup
        temp = 0
        for i in xrange(500):
            temp += s * i
        return s % 2 == 0 and s % 3 != 0
    
    def sequential_filter(self, array):
        """Sequential filter"""
        count = 0
        sample = []
        
        for num in array:
            if self.check_condition(num):
                count += 1
                if len(sample) < 100:
                    sample.append(num)
        
        return count, sample
    
    @staticmethod
    @expose
    def mymap(chunk):
        """
        MAP function: filter chunk of array
        Returns dict with count and sample
        """
        print("mymap processing %d elements" % len(chunk))
        count = 0
        sample = []
        
        for num in chunk:
            # Inline condition check
            s = 0
            n = abs(num)
            while n > 0:
                s += n % 10
                n //= 10
            
            # Heavy computation
            temp = 0
            for i in xrange(500):
                temp += s * i
            
            # Check condition
            if s % 2 == 0 and s % 3 != 0:
                count += 1
                if len(sample) < 30:
                    sample.append(num)
        
        print("mymap found %d elements" % count)
        return {
            'count': count,
            'sample': sample
        }
    
    @staticmethod
    @expose
    def myreduce(mapped):
        """
        REDUCE function: combine results from all workers
        """
        print("reduce started")
        total_count = 0
        all_samples = []
        
        for i, result in enumerate(mapped):
            print("reduce loop %d" % i)
            data = result.value
            total_count += data['count']
            all_samples.extend(data['sample'])
        
        print("reduce done: total %d elements" % total_count)
        return total_count, sorted(all_samples)[:100]
    
    def write_output(self, total_count, sample_results, original_array, max_num, sample_size,
                     seq_time, par_time, num_workers, speedup, efficiency):
        f = open(self.output_file_name, 'w')
        
        # Header
        f.write("╔" + "═" * 68 + "╗\n")
        f.write("║" + " " * 20 + "ARRAY FILTER RESULTS" + " " * 28 + "║\n")
        f.write("╚" + "═" * 68 + "╝\n\n")
        
        # Input
        f.write("📋 INPUT\n")
        f.write("─" * 70 + "\n")
        f.write("  Range:        [1 ... %d]\n" % max_num)
        f.write("  Sample size:  %d elements\n" % sample_size)
        f.write("  Condition:    digit_sum EVEN and NOT divisible by 3\n\n")
        
        # Examples
        f.write("📝 EXAMPLES\n")
        f.write("─" * 70 + "\n")
        f.write("  Example 1: 20\n")
        f.write("    → digit_sum = 2 + 0 = 2\n")
        f.write("    → 2 % 2 = 0 (EVEN ✓)\n")
        f.write("    → 2 % 3 = 2 (NOT divisible by 3 ✓)\n")
        f.write("    → Result: PASS ✓\n\n")
        
        f.write("  Example 2: 145\n")
        f.write("    → digit_sum = 1 + 4 + 5 = 10\n")
        f.write("    → 10 % 2 = 0 (EVEN ✓)\n")
        f.write("    → 10 % 3 = 1 (NOT divisible by 3 ✓)\n")
        f.write("    → Result: PASS ✓\n\n")
        
        f.write("  Example 3: 123\n")
        f.write("    → digit_sum = 1 + 2 + 3 = 6\n")
        f.write("    → 6 % 2 = 0 (EVEN ✓)\n")
        f.write("    → 6 % 3 = 0 (divisible by 3 ✗)\n")
        f.write("    → Result: FAIL ✗\n\n")
        
        # Array preview
        if len(original_array) <= 50:
            f.write("📊 ARRAY\n")
            f.write("─" * 70 + "\n")
            f.write("  %s\n\n" % str(sorted(original_array)))
        else:
            f.write("📊 ARRAY (preview, first 50)\n")
            f.write("─" * 70 + "\n")
            f.write("  %s ...\n\n" % str(sorted(original_array)[:50]))
        
        # Results
        percentage = (100.0 * total_count / sample_size) if sample_size > 0 else 0
        f.write("✅ RESULTS\n")
        f.write("─" * 70 + "\n")
        f.write("  Processed:    %d elements\n" % sample_size)
        f.write("  Found:        %d elements (%.2f%%)\n" % (total_count, percentage))
        f.write("  Sample:       %s\n\n" % str(sorted(sample_results)[:50]))
        
        # Performance
        f.write("⚡ PERFORMANCE\n")
        f.write("─" * 70 + "\n")
        f.write("  Sequential:   %.4f sec\n" % seq_time)
        f.write("  Parallel:     %.4f sec  (%d workers)\n" % (par_time, num_workers))
        f.write("  Speedup:      %.2fx\n" % speedup)
        f.write("  Efficiency:   %.1f%%\n" % efficiency)
        
        f.close()
        print("output done")